"""Isolated 50 Hz sling benchmark. No motion authority or controller admission."""
import argparse
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import platform
import select
import socket
import struct
import subprocess
import sys
import tempfile
import time
from collections import deque
from contextlib import contextmanager

import numpy as np

from bridge import Config, HERE, load_table, require, verify
from imu import Fusion
from rise_preflight import read_neutral
from shadow import HEADER, DEADLINE_NS, fresh, receive_only, order_hash
from sling_feedback import (LOCK, POCKET, SETUP, KCAN, PROBE, PROBE_SHA,
                            check_xbox, can_snapshot, check_link, motor_report)

clock = time.monotonic_ns


@contextmanager
def child(args, **kwargs):
    proc = subprocess.Popen(args, **kwargs)
    try:
        yield proc
    finally:
        if proc.stdin:
            proc.stdin.close()
        try:
            proc.wait(3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        if proc.stdout:
            proc.stdout.close()


def imu_frame_evidence(raw, rx_ns):
    tick, *words = struct.unpack_from(">H7h",raw,8)
    axes = ("ax","ay","az","gx","gy","gz")
    return dict(rx_monotonic_ns=rx_ns, tick_us=tick, payload_hex=raw[8:24].hex(),
                raw_counts=dict(zip(axes,words)), auxiliary_word=words[6],
                endpoint_axes=[name for name,v in zip(axes,words) if v in (-32768,32767)])


def imu_stream(sock, fusion, stats):
    sock.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FD_FRAMES, 1)
    sock.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER, struct.pack("=II",1,0xc00007ff))
    sock.setsockopt(socket.SOL_SOCKET, 35, 1)
    sock.setsockopt(socket.SOL_SOCKET, 40, 1)
    sock.bind(("spriteimu0",))
    sock.settimeout(.1)
    prev = None
    recent = deque(maxlen=16)
    stats.update(samples=0, max_gap_us=0)
    while True:
        raw, ancillary, flags, _ = sock.recvmsg(72,128)
        require(len(raw)==72 and not flags & (socket.MSG_TRUNC|socket.MSG_CTRUNC), "IMU truncated")
        ident, size, fd = struct.unpack_from("=IBB",raw)
        require(ident==1 and size==16 and fd & 1, "IMU frame format")
        meta = {k:v for level,k,v in ancillary if level==socket.SOL_SOCKET}
        require(40 not in meta, "IMU overflow")
        sec, ns = struct.unpack("=qq",meta[35])
        rx = sec*10**9+ns
        now = clock()
        age = time.time_ns()-rx
        require(0<=age<30_000_000, "Stale IMU")
        tick,*data = struct.unpack_from(">H7h",raw,8)
        if prev is None:
            first = stamp = rx
        else:
            require(0<=rx-last_rx<30_000_000, "IMU timestamp gap")
            gap = (tick-prev)%65536
            stats["max_gap_us"] = max(gap,stats["max_gap_us"])
            stamp += gap*1000
        prev,last_rx = tick,rx
        rx_ns = now-age
        try:
            result = fusion.add(stamp,data[:6])
        except ValueError as exc:
            # Only expand the retained frames on failure. Never feed a rejected frame to the actor.
            observed = clock()
            stats["fusion_fault"] = dict(reason=str(exc), sample=stats["samples"]+1,
                observed_monotonic_ns=observed, frame=imu_frame_evidence(raw,rx_ns),
                previous=[imu_frame_evidence(*frame) for frame in recent])
            raise
        recent.append((raw,rx_ns))
        stats["samples"] += 1
        if result:
            if fusion.accel_clip_ns:
                if "accel_clip" not in stats:
                    stats["accel_clip"] = dict(samples=0, max_duration_ns=0, axes={},
                                               first=imu_frame_evidence(raw,rx_ns))
                clip = stats["accel_clip"]
                clip["samples"] += 1
                clip["max_duration_ns"] = max(clip["max_duration_ns"],fusion.accel_clip_ns)
                for axis,value in zip(("ax","ay","az"), data):
                    if value == 32767:
                        clip["axes"][axis] = clip["axes"].get(axis,0)+1
            if "calibration_s" not in stats:
                stats.update(calibration_s=(stamp-first)/1e9, calibration_samples=fusion.count,
                             bias=result["gyro_bias_body_rad_s"])
            yield rx_ns, result["imu_p0"]
        else:
            require(stamp-first<8_000_000_000, "IMU calibration timeout")


def read_line(worker, deadline):
    remaining = deadline-clock()
    if remaining<=0 or not select.select([worker.stdout],[],[],remaining/1e9)[0]:
        return None
    line = worker.stdout.readline()
    require(line, "Inference process exited")
    return line.split()


def tick_loop(peer, sock, readings, actor, xbox, cfg, count, inject, stats, log):
    from motion_controller.core import Inputs
    commands = Inputs()
    expected = order_hash(cfg.motors)
    last_motor = last_imu = 0
    violations = stats["joint_soft_limit_exceptions"] = {}
    stats.update(xbox_neutral=0, accepted=0, latched=False, after_fault=0)
    imu_rx, imu = next(readings)
    for i in range(count):
        wait_start = clock()
        while True:
            require(clock()-wait_start<100_000_000, "Missing state packet")
            readable = select.select([sock,peer],[],[],.1)[0]
            require(readable, "Feedback timeout")
            if sock in readable:
                imu_rx, imu = next(readings)
            if peer in readable:
                break
            if last_motor:
                require(clock()-last_motor<40_000_000, "State stream stalled")
        data = peer.recv(529)
        require(len(data)==528, "Invalid state length")
        magic,ver,kind,num,stamp,order = HEADER.unpack_from(data)
        require((magic,ver,kind,num,order)==(b"SPRT",1,1,i+1,expected), "Invalid state header")
        arrival = clock()
        fresh(stamp,arrival)
        fresh(imu_rx,arrival)
        if i:
            require(10_000_000<=stamp-last_motor<=30_000_000 and imu_rx>last_imu, "Feedback cadence")
        last_motor,last_imu = stamp,imu_rx
        motors = np.frombuffer(data,dtype="<f8",offset=32)
        require(np.all(np.isfinite(motors)) and np.all(motors[:31]>=cfg.hard_low)
                and np.all(motors[:31]<=cfg.hard_high) and np.all(abs(motors[31:])<=cfg.speed),
                "Invalid motor feedback")
        require(np.all(motors[:31]>=cfg.motor_low) and np.all(motors[:31]<=cfg.motor_high),
                "Motor soft limit")
        q = cfg.kin.joints(motors[:31])
        for j in np.flatnonzero((q<cfg.low)|(q>cfg.high)):
            info = violations.setdefault(cfg.joints[j],dict(low=cfg.low[j],high=cfg.high[j],
                                                           minimum=q[j],maximum=q[j],samples=0))
            info.update(minimum=min(info["minimum"],q[j]), maximum=max(info["maximum"],q[j]),
                        samples=info["samples"]+1)
        pad = read_neutral(xbox)
        stats["xbox_neutral"] += 1
        commands.update(i/50,pad,False)
        oldest = min(stamp,imu_rx)
        deadline = oldest+DEADLINE_NS
        mode = 3 if 100<=i<1060 else 2
        row = [i,stamp,imu_rx,arrival,mode,*pad.axes]
        fresh(oldest,clock())
        if stats["latched"]:
            stats["after_fault"] += 1
            log.append(row+["blocked",None,None,None,None])
            continue
        fault = i==inject
        frame = i-100 if mode==3 else -1
        request = struct.pack("<75d",i,mode,int(fault),*motors,*imu,*commands.cmd)
        require(actor.stdin.write(request)==len(request), "Short actor request")
        reply = read_line(actor,deadline)
        if fault:
            require(reply==[b"DELAY",str(i).encode()], "Injection unconfirmed")
            require(read_line(actor,deadline) is None and clock()>=deadline, "Expected deadline miss")
            stats.update(latched=True, timeout_seq=i, detection_age_ms=(clock()-oldest)/1e6)
            log.append(row+["timeout",None,None,None,None])
            continue
        end = clock()
        require(reply is not None and end<=deadline, f"Unexpected deadline miss at {i}")
        require(len(reply)==5 and reply[:3]==[b"OK",str(i).encode(),str(frame).encode()], "Actor frame mismatch")
        duration, peak = map(float,reply[3:])
        require(0<=duration<=20 and 0<=peak<=20, "Invalid actor diagnostics")
        stats["accepted"] += 1
        log.append(row+["ok",frame,duration,(end-oldest)/1e6,peak])
    if inject is not None:
        late = read_line(actor,clock()+100_000_000)
        require(stats["latched"] and stats["accepted"]==inject and stats["after_fault"]==count-inject-1
                and late and late[:3]==[b"OK",str(inject).encode(),str(inject-100).encode()]
                and float(late[3])>=60, "Delay or containment unproven")
        stats.update(discarded_late_ms=float(late[3]))


def metrics(values):
    return dict(zip(("p50","p95","p99","max"),np.percentile(values,[50,95,99,100]).tolist()))


def trial(cfg, rows, out, inject, stats):
    from xbox import Xbox
    count = 1160 if inject is None else 150
    stats.update(passed=False, expected=count, imu={})
    out.mkdir()
    inventory = out/"inventory.tsv"
    fields = "interface motor_name can_id master_id position_min_rad position_max_rad velocity_min_rad_s velocity_max_rad_s"
    inventory.write_text("".join("\t".join(m[k] for k in fields.split())+"\n" for m in rows))
    path = os.path.relpath(out/"s")
    probe = ["taskset","-c","4",PROBE,inventory,str(math.ceil(count/50)+2),"500",out/"can",
             "ZERO_GAIN_DISABLED_MOTORS_ONLY","--state-socket",path,"--state-frames",str(count)]
    log = []
    xbox = Xbox("/dev/input/js0")
    try:
        with child(["taskset","-c","5",HERE/"build/sling_inference",cfg.bundle],
                   stdin=subprocess.PIPE,stdout=subprocess.PIPE,bufsize=0) as actor:
            require(actor.stdin.write(cfg.profile.tobytes())==cfg.profile.nbytes, "Incomplete profile")
            require(read_line(actor,clock()+10**10)==[b"READY"], "Actor startup failed")
            with socket.socket(socket.AF_CAN,socket.SOCK_RAW,socket.CAN_RAW) as sock, Fusion("sling") as fusion:
                readings = imu_stream(sock,fusion,stats["imu"])
                next(readings)
                read_neutral(xbox)
                verify(PROBE,PROBE_SHA)
                with child(probe) as can:
                    start = clock()
                    while not Path(path).exists():
                        require(clock()-start<2_000_000_000 and can.poll() is None, "Probe startup failed")
                        time.sleep(.0005)
                    with receive_only(path) as peer:
                        tick_loop(peer,sock,readings,actor,xbox,cfg,count,inject,stats,log)
            require(can.returncode==0, "CAN transport failed")
        require(actor.returncode==0, "Actor failed")
    finally:
        xbox.close()
        with (out/"ticks.csv").open("x") as f:
            w = csv.writer(f)
            w.writerow("seq motor_ns imu_ns received_ns mode forward left yaw status frame actor_ms age_ms raw_peak".split())
            w.writerows(log)
        for mode,key in ((2,"walk"),(3,"dance")):
            ok = [r for r in log if r[4]==mode and r[8]=="ok"]
            if ok:
                stats[key] = dict(frames=len(ok),actor_ms=metrics([r[10] for r in ok]),
                                  age_ms=metrics([r[11] for r in ok]))
        if len(log)>1:
            stats["rate_hz"] = (len(log)-1)*1e9/(log[-1][3]-log[0][3])
        if (out/"can.json").exists():
            summary = json.loads((out/"can.json").read_text())
            stats["transport"] = {k:v for k,v in summary.items() if k!="motors"}
            details = motor_report(out,rows)
            (out/"motors.json").write_text(json.dumps(details,indent=2))
            stats["disabled_observed"] = details["disabled_observed"]
    require(details["passed"] and summary["state_frames_sent"]==count and summary["actor_write_half_closed"]
            and summary["state_socket_reverse_bytes"]==0 and len(log)==count, "Transport audit failed")
    stats["passed"] = True


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("release",type=Path)
    ap.add_argument("--poll-disabled",required=True,action="store_true")
    args = ap.parse_args()
    require(platform.node().split(".")[0]=="tony-jetson" and platform.machine()=="aarch64","Wrong board")
    cfg = Config(args.release)
    rows = load_table("motors")
    require(len(rows)==31,"Incomplete inventory")
    out = Path(tempfile.mkdtemp(prefix="qual-",dir=HERE/"build"))
    print(out,flush=True)
    report = dict(scope="isolated_sling_diagnostics",supine_checked=False,
                  controller_admission=False,passed=False)
    env = dict(os.environ,PYTHONPATH=f"{POCKET}/runtime/src:{POCKET}/runtime/tools")
    subprocess.run([sys.executable,"-B",POCKET/"scripts/check_kcan.py",SETUP,LOCK,"canfd"],check=True,env=env)
    with LOCK.open("r+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        verify(PROBE,PROBE_SHA)
        subprocess.run([PROBE,"--self-test"],check=True)
        require(Path("/sys/module/kcan/srcversion").read_text().strip()==KCAN,"KCAN version mismatch")
        usb = Path("/sys/class/net/spriteimu0/device").resolve().parent
        require([(usb/k).read_text().strip() for k in ("idVendor","idProduct")]==["0c72","0012"],
                "Unexpected IMU adapter")
        try:
            report["xbox"] = check_xbox()
            for name,inject in (("normal",None),("delay",100)):
                links = can_snapshot()
                for bus in ("spriteimu0","kcan1","kcan2","kcan3","kcan4"):
                    check_link(bus,links)
                (out/(name+"-before.json")).write_text(json.dumps(links,indent=2))
                report[name] = {}
                print("Starting",name,flush=True)
                trial(cfg,rows,out/name,inject,report[name])
                after = can_snapshot()
                (out/(name+"-after.json")).write_text(json.dumps(after,indent=2))
                for bus in ("spriteimu0","kcan1","kcan2","kcan3","kcan4"):
                    check_link(bus,after)
                    for direction in ("rx","tx"):
                        for key in ("errors","dropped"):
                            require(after[bus]["stats64"][direction][key]==links[bus]["stats64"][direction][key],
                                    f"{bus} {direction} {key} increased")
                print(name,report[name],flush=True)
            report["passed"] = True
        except Exception as exc:
            report["error"] = repr(exc)
            raise
        finally:
            (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
