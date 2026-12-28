"""Jetson 253 sling diagnostics. No policy, mode change or drive enable path."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import platform
import socket
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np

from bridge import Config, HERE, load_table, require, verify
from imu import Fusion
from rise_preflight import wait_for_xbox

HOME = Path.home()
LOCK = HOME / "supermimic-run002-20261106/commissioning.lock"
SETUP = HOME / "mac-gpc-swing4-50/jetson-usb-names"
POCKET = HOME / "pocket253"
PROBE = HERE / "build/disabled_probe"
PROBE_SHA = "bc42126a6bd8d4c75d01ea37f25ecd2868303e4c00ef2b36da5351866cbe0066"
KCAN = "404E8D65A6EFF60079EAEC1"


def can_snapshot():
    data = json.loads(subprocess.check_output(["ip", "-j", "-s", "-d", "link", "show", "type", "can"]))
    return {r["ifname"]: r for r in data}


def check_link(name, links):
    dev = links[name]
    info = dev["linkinfo"]["info_data"]
    require("UP" in dev["flags"] and dev["mtu"] == 72, f"{name} down or not CAN FD")
    require(info.get("state") == "ERROR-ACTIVE" and info["bittiming"]["bitrate"] == 1000000
            and info["data_bittiming"]["bitrate"] == 5000000, f"{name} link settings")


def check_xbox(xbox=None):
    from xbox import Xbox
    base = Path("/sys/class/input/js0/device")
    require(base.is_dir(), "Xbox js0 absent")
    identity = [(base/"id"/field).read_text().strip() for field in ("bustype","vendor","product")]
    require(identity == ["0005","045e","0b13"], "Unexpected Xbox identity")
    owned = xbox is None
    if owned:
        xbox = Xbox("/dev/input/js0")
    try:
        xbox.open()
        axes = bytearray(64)
        fcntl.ioctl(xbox.fd, 0x80406a32, axes)
        require([axes[i] for i in (0,1,2,3,5)] == [0,1,2,5,10], "Unexpected Xbox axes")
        samples = wait_for_xbox(xbox)
        return dict(name=(base/"name").read_text().strip(), neutral_samples=len(samples),
                    initial_sticks_raw=[xbox.initial_sticks.get(i) for i in xbox.STICKS],
                    peak_axes=np.max(np.abs(samples),axis=0).tolist(), buttons=dict(zip(("A","LB","RB"),xbox.ids)))
    finally:
        if owned:
            xbox.close()


def check_imu(out):
    usb = (Path("/sys/class/net/spriteimu0/device").resolve()).parent
    require([(usb/key).read_text().strip() for key in ("idVendor","idProduct")] == ["0c72","0012"],
            "Unexpected IMU adapter")
    check_link("spriteimu0", can_snapshot())
    samples = []
    with socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as sock, Fusion("sling") as fusion:
        sock.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FD_FRAMES, 1)
        sock.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER, struct.pack("=II",1,0xc00007ff))
        sock.setsockopt(socket.SOL_SOCKET, 35, 1)  # SO_TIMESTAMPNS on Linux aarch64
        sock.bind(("spriteimu0",))
        sock.settimeout(1)
        start = time.monotonic()
        previous = None
        max_gap = 0
        while True:
            require(time.monotonic()-start < 8, "IMU calibration timed out")
            raw, ancillary, flags, _ = sock.recvmsg(72, 128)
            require(len(raw)==72 and not flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC), "Truncated IMU frame")
            ident, size, fd_flags = struct.unpack_from("=IBB", raw)
            require(ident==1 and size==16 and fd_flags & 1, "IMU frame format")
            sec, nano = struct.unpack("=qq", next(v for l,k,v in ancillary if l==socket.SOL_SOCKET and k==35))
            rx = sec*10**9+nano
            require(0 <= time.time_ns()-rx < 30000000, "Stale IMU sample")
            tick, *counts = struct.unpack_from(">H7h", raw, 8)
            if previous is None:
                first = ns = rx
            else:
                require(0 <= rx-last_rx < 30000000, "IMU RX gap")
                gap = (tick-previous)%65536
                max_gap = max(gap,max_gap)
                ns += gap*1000
            last_rx, previous = rx, tick
            samples.append([rx,tick,*counts])
            result = fusion.add(ns,counts[:6])
            if result:
                break
    with (out/"imu.csv").open("x") as f:
        writer = csv.writer(f)
        writer.writerow("kernel_rx_ns sensor_tick_us raw_ax raw_ay raw_az raw_gx raw_gy raw_gz raw_temp".split())
        writer.writerows(samples)
    return dict(samples=len(samples), duration_s=(ns-first)/1e9, max_sample_gap_us=max_gap,
                tilt_deg=float(np.degrees(np.arccos(np.clip(result["up_body"][2],-1,1)))), **result)


def decode(payload, row):
    b = bytes.fromhex(payload)
    require(len(b)==8 and b[0]==int(row["can_id"]), "Non-disabled or mismatched motor reply")
    def field(raw, name, unit, bits):
        lo = float(row[f"{name}_min_{unit}"])
        hi = float(row[f"{name}_max_{unit}"])
        return lo+(hi-lo)*raw/(2**bits-1)
    return [field(b[1]*256+b[2],"position","rad",16),
            field(b[3]*16+(b[4]>>4),"velocity","rad_s",12),
            field((b[4]&15)*256+b[5],"torque","nm",12), b[6], b[7]]


def motor_report(out, rows):
    summary = json.loads((out/"can.json").read_text())
    frames = [[] for _ in rows]
    with (out/"can.csv").open() as f:
        for rec in csv.DictReader(f):
            index = int(rec["motor_index"])
            require(0 <= index < len(rows), "Unexpected motor index")
            frames[index].append(decode(rec["payload_hex"],rows[index]))
    results = []
    for cfg, feedback, meta in zip(rows, frames, summary["motors"]):
        require(meta["name"]==cfg["motor_name"] and len(feedback)==meta["rx"], "Inventory mismatch")
        r = dict(bus=cfg["interface"], can_id=int(cfg["can_id"]), **meta,
                 disabled_observed=bool(feedback))
        if feedback:
            q,v,t,mos,rotor = np.array(feedback).T
            r.update(last_position_rad=float(q[-1]), peak_speed_rad_s=float(abs(v).max()),
                     peak_torque_nm=float(abs(t).max()), peak_mos_c=int(mos.max()), peak_rotor_c=int(rotor.max()),
                     hard_range_ok=bool(q.min()>=float(cfg["hard_position_min_rad"]) and
                                        q.max()<=float(cfg["hard_position_max_rad"])),
                     temperature_ok=bool(mos.max()<float(cfg["mos_temperature_limit_c"]) and
                                         rotor.max()<float(cfg["rotor_temperature_limit_c"])))
        results.append(r)
    count = sum(m["disabled_observed"] for m in results)
    passed = (summary["passed"] and count==31 and summary["enable_attempts"]==0 and
              not summary["nonzero_gain_or_feedforward_tx"] and not summary["discarded_timestamp_frames"]
              and all(m["temperature_ok"] and m["hard_range_ok"] for m in results))
    return dict(passed=passed, disabled_observed=count, tx=summary["tx"], rx=summary["rx"],
                enable_attempts=summary["enable_attempts"], error=summary["error"], motors=results)


def poll(out, rows):
    verify(PROBE, PROBE_SHA)
    subprocess.run([PROBE,"--self-test"],check=True)
    require(Path("/sys/module/kcan/srcversion").read_text().strip()==KCAN, "KCAN version mismatch")
    links = can_snapshot()
    for i in range(1,5):
        check_link(f"kcan{i}", links)
    inventory = out/"inventory.tsv"
    inventory.write_text("".join("\t".join(m[k] for k in ("interface","motor_name","can_id","master_id"))+"\n"
                                 for m in rows))
    result = subprocess.run([PROBE,inventory,"2","50",out/"can","ZERO_GAIN_DISABLED_MOTORS_ONLY"],
                            timeout=5, check=False)
    report = motor_report(out, rows)
    report["passed"] &= result.returncode==0
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("--poll-disabled", action="store_true",help="Send only bounded zero-gain feedback polls")
    args = parser.parse_args()
    require(platform.node().split(".")[0]=="tony-jetson" and platform.machine()=="aarch64", "Wrong board")
    Config(args.release)
    rows = load_table("motors")
    require(len(rows)==31, "Expected 31 motors")
    out = Path(tempfile.mkdtemp(prefix="sling-",dir=HERE/"build"))
    print(out,flush=True)
    report = dict(scope="sling_feedback", policy_started=False, hardware_qualification="not_run",
                  motor_poll_requested=args.poll_disabled)
    def run(key, fn):
        try:
            report[key] = {"passed": True, **fn()}
        except Exception as exc:
            report[key] = dict(passed=False, error=str(exc))
        print(key, {k:v for k,v in report[key].items() if k!="motors"},flush=True)
        (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        return report[key]["passed"]
    def preflight():
        env = dict(os.environ, PYTHONPATH=f"{POCKET}/runtime/src:{POCKET}/runtime/tools")
        check = subprocess.run([sys.executable,"-B",POCKET/"scripts/check_kcan.py",SETUP,LOCK,"canfd"],
                               text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=env)
        return dict(passed=check.returncode==0, message=check.stdout.strip(), exit_code=check.returncode)
    ok = run("can",preflight)
    with LOCK.open("r+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (out/"before.json").write_text(json.dumps(can_snapshot(),indent=2))
        imu = run("imu",lambda: check_imu(out))
        xbox = run("xbox",check_xbox)
        if args.poll_disabled and ok and imu and xbox:
            run("motor_feedback",lambda: poll(out, rows))
        else:
            run("motor_feedback",lambda: dict(passed=False, status="not_run", disabled_observed=None))
        (out/"after.json").write_text(json.dumps(can_snapshot(),indent=2))
    if not all(report[k]["passed"] for k in ("can","imu","xbox","motor_feedback")):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
