"""Collect supine telemetry on Jetson 253. No actor, setpoint or enable path."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import platform
import select
import socket
import subprocess
import sys
import tempfile
import time

import numpy as np

from bridge import Config, HERE, load_table, require, verify
from imu import Fusion, body_rotation, waist_rotation
from qualify_sling import child, clock, imu_stream
from rise_preflight import read_neutral
from shadow import HEADER, fresh, receive_only, order_hash
from sling_feedback import (LOCK, POCKET, SETUP, KCAN, PROBE, PROBE_SHA,
                            check_xbox, can_snapshot, check_link, motor_report)

COUNT = 401


def capture(cfg, out, rows, summary, samples, observer=None):
    from xbox import Xbox
    path = os.path.relpath(out/"s")
    inv = out/"inventory.tsv"
    fields = "interface motor_name can_id master_id position_min_rad position_max_rad velocity_min_rad_s velocity_max_rad_s"
    inv.write_text("".join("\t".join(m[k] for k in fields.split())+"\n" for m in rows))
    count = observer.frame_count if observer is not None else COUNT
    args = ["taskset","-c","4",PROBE,inv,str(count//50+3),"500",out/"can",
            "ZERO_GAIN_DISABLED_MOTORS_ONLY","--state-socket",path,"--state-frames",str(count)]
    realtime = observer is not None and observer.threads
    if realtime:
        args[:3] = ["taskset","-c","2","chrt","--fifo","50"]
    expected = order_hash(cfg.motors)
    xbox = Xbox("/dev/input/js0")
    try:
        summary["xbox"] = check_xbox(xbox)
        with socket.socket(socket.AF_CAN,socket.SOCK_RAW,socket.CAN_RAW) as sock, Fusion("supine") as fusion:
            readings = imu_stream(sock,fusion,summary["imu"])
            _, initial = next(readings)
            summary["imu"]["initial_p0"] = initial
            summary["imu"]["initial_tilt_deg"] = tilt(body_rotation(initial))
            read_neutral(xbox)
            verify(PROBE,PROBE_SHA)
            with child(args) as can:
                start = clock()
                while not Path(path).exists():
                    require(clock()-start<2_000_000_000 and can.poll() is None, "Probe startup failed")
                    time.sleep(.0005)
                if realtime:
                    observer.verify_schedule(can.pid)
                with receive_only(path) as peer:
                    imu_rx, imu = next(readings)
                    for i in range(count):
                        start = clock()
                        while True:
                            ready = select.select([sock,peer],[],[],.04)[0]
                            require(ready and clock()-start<40_000_000, "State timeout")
                            if sock in ready:
                                imu_rx, imu = next(readings)
                            if peer in ready:
                                break
                        data = peer.recv(529)
                        require(len(data)==528, "State packet length")
                        magic,ver,kind,num,stamp,order = HEADER.unpack_from(data)
                        require((magic,ver,kind,num,order)==(b"SPRT",1,1,i+1,expected), "State header")
                        if i:
                            require(10_000_000<=stamp-last<=30_000_000 and imu_rx>previous, "Lost cadence")
                        last,previous = stamp,imu_rx
                        now = clock()
                        fresh(stamp,now)
                        fresh(imu_rx,now)
                        pad = read_neutral(xbox)
                        motors = np.frombuffer(data,dtype="<f8",offset=32)
                        require(np.isfinite(motors).all(), "Invalid feedback")
                        q = cfg.kin.joints(motors[:31])
                        root = body_rotation(imu)
                        waist = waist_rotation(root,q)
                        samples.append((stamp,imu_rx,now,*motors,*imu,*pad.axes))
                        require(tilt(root)<=15 and tilt(waist)<=15, "Outside supine orientation limits")
                        require(np.all(np.abs(motors[31:])<=cfg.speed), "Motor speed limit")
                        require(np.all((motors[:31]>=cfg.hard_low)&(motors[:31]<=cfg.hard_high)),
                                "Measured motor hard limit violation")
                        if observer is not None:
                            observer.observe(i, data, imu_rx, imu, pad, q)
            require(can.returncode==0, "CAN probe failed")
    finally:
        xbox.close()


def tilt(R):
    return float(np.degrees(np.arccos(np.clip(R[2,0],-1,1))))


def bounds(data,low,high,names):
    return {name:dict(min=float(x.min()),max=float(x.max()),limits=[a,b])
            for x,a,b,name in zip(data.T,low,high,names) if x.min()<a or x.max()>b}


def analyze(cfg, samples):
    data = np.asarray(samples)
    motor = data[:,3:34]
    q = cfg.kin.joints(motor)
    root = [body_rotation(s[65:72]) for s in data]
    waist = [waist_rotation(r,j) for r,j in zip(root,q)]
    return dict(count=len(data),max_age_ms=float(np.max(data[:,2]-data[:,:2].min(axis=1))/1e6),
                max_root_tilt_deg=max(map(tilt,root)),max_waist_tilt_deg=max(map(tilt,waist)),
                peak_joint_range_rad=float(np.ptp(q,axis=0).max()),joint_rad=q[0].tolist(),
                joint_exceptions=bounds(q,cfg.low,cfg.high,cfg.joints),
                motor_soft_exceptions=bounds(motor,cfg.motor_low,cfg.motor_high,cfg.motors),
                motor_hard_exceptions=bounds(motor,cfg.hard_low,cfg.hard_high,cfg.motors))


def main(observer=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("release",type=Path)
    ap.add_argument("--poll-disabled",required=True,action="store_true")
    args = ap.parse_args()
    require(platform.node().split(".")[0]=="tony-jetson" and platform.machine()=="aarch64","Wrong board")
    cfg = Config(args.release)
    count = observer.frame_count if observer is not None else COUNT
    rows = load_table("motors")
    require(len(rows)==31,"Incomplete inventory")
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
        # Load the SocketCAN protocol before the first counter snapshot after boot.
        # This unbound socket never sends frames or queues IMU data while waiting for Xbox.
        with socket.socket(socket.AF_CAN,socket.SOCK_RAW,socket.CAN_RAW):
            links = can_snapshot()
        buses = ("spriteimu0","kcan1","kcan2","kcan3","kcan4")
        for bus in buses:
            check_link(bus,links)
        out = Path(tempfile.mkdtemp(prefix="supine-" if observer is None else "link-",dir=HERE/"build"))
        print(out,flush=True)
        (out/"before.json").write_text(json.dumps(links,indent=2))
        info = dict(scope="disabled_supine_capture",boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                    imu={},controller_admission=False,capture_passed=False)
        samples = []
        try:
            if observer is not None:
                info["scope"] = "disabled_live_rise_diagnostics"
            capture(cfg,out,rows,info,samples,observer)
            if observer is not None:
                observer.finish()
            after = can_snapshot()
            (out/"after.json").write_text(json.dumps(after,indent=2))
            for bus in buses:
                check_link(bus,after)
                for direction in ("rx","tx"):
                    for key in ("errors","dropped"):
                        require(after[bus]["stats64"][direction][key]==links[bus]["stats64"][direction][key],
                                f"{bus} {direction} {key} increased")
            info["capture_passed"] = len(samples)==count
        except Exception as exc:
            info["error"] = repr(exc)
            raise
        finally:
            if observer is not None:
                info["observer"] = observer.save(out)
            if samples:
                with (out/"state.csv").open("x") as f:
                    w = csv.writer(f)
                    w.writerow(["motor_ns","imu_ns","received_ns"]+cfg.motors+["d_"+n for n in cfg.motors]+
                               "gx gy gz qw qx qy qz forward left yaw".split())
                    w.writerows(samples)
                info["pose"] = analyze(cfg,samples)
            if (out/"can.json").exists():
                can = json.loads((out/"can.json").read_text())
                report = motor_report(out,rows)
                (out/"motors.json").write_text(json.dumps(report,indent=2))
                info["disabled_observed"] = report["disabled_observed"]
                info["transport"] = {k:v for k,v in can.items() if k!="motors"}
                info["capture_passed"] &= bool(report["passed"] and can["actor_write_half_closed"]
                    and can["state_socket_reverse_bytes"]==0 and can["state_frames_sent"]==count)
            else:
                info["capture_passed"] = False
            (out/"report.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")
            print(info,flush=True)
        require(info["capture_passed"],"Supine capture failed")


if __name__=="__main__":
    main()
