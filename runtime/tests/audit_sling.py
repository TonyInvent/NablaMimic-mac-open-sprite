"""Audit one saved sling run without device access or third-party modules."""
import csv
import json
from pathlib import Path
import sys


def check(ok, message):
    if not ok:
        raise ValueError(message)


def audit(root, trial):
    d = root/trial
    start, end = (json.loads((root/f"{trial}-{point}.json").read_text()) for point in ("before","after"))
    info = json.loads((d/"can.json").read_text())
    motors = json.loads((d/"motors.json").read_text())["motors"]
    check(len(motors)==31 and info["passed"] and info["actor_write_half_closed"], "Probe incomplete")
    check(not any(info[key] for key in ("state_socket_reverse_bytes","enable_attempts",
              "nonzero_gain_or_feedforward_tx","discarded_timestamp_frames")), "Transport invariant")
    buses = {}
    for bus in ("kcan1","kcan2","kcan3","kcan4","spriteimu0"):
        def diff(direction, key):
            return end[bus]["stats64"][direction][key]-start[bus]["stats64"][direction][key]
        check(all(diff(direction,k)==0 for direction in ("rx","tx") for k in ("dropped","errors")),
              f"CAN errors on {bus}")
        rx,tx = diff("rx","packets"), diff("tx","packets")
        if bus=="spriteimu0":
            check(tx==0 and rx>0,"IMU traffic")
        else:
            check(rx==tx==sum(m["tx"] for m in motors if m["bus"]==bus),f"CAN counts on {bus}")
            buses[bus] = rx
    replies = [0]*31
    with (d/"can.csv").open() as stream:
        for row in csv.DictReader(stream):
            j = int(row["motor_index"])
            data = bytes.fromhex(row["payload_hex"])
            check(0<=j<31 and len(data)==8 and data[0]==motors[j]["can_id"],"Motor status or ID")
            check(int(row["hardware_timestamp_ns"])>0 and int(row["software_timestamp_ns"])>0,"CAN timestamp")
            replies[j] += 1
    check(all(n==m["rx"] and n>0 and m["hard_range_ok"] and m["temperature_ok"]
              for n,m in zip(replies,motors)),"Drive audit")
    check(sum(replies)==info["rx"] and sum(buses.values())==info["tx"],"Unexpected packet totals")
    with (d/"ticks.csv").open() as f:
        ticks = list(csv.DictReader(f))
    check(len(ticks)==info["state_frames_sent"]==(1160 if trial=="normal" else 150),"Tick count")
    for i,r in enumerate(ticks):
        expected = "ok" if trial=="normal" or i<100 else ("timeout" if i==100 else "blocked")
        check(int(r["seq"])==i and r["status"]==expected,"Latch or sequence")
        check(all(float(r[k])==0 for k in ("forward","left","yaw")),"Xbox axes changed")
        if expected=="ok":
            check(0<float(r["actor_ms"])<=float(r["age_ms"])<=20,"Deadline")
            check(int(r["frame"])==(i-100 if 100<=i<1060 else -1),"Frame reset")
        else:
            check(not r["actor_ms"] and not r["frame"],"Late result used")
    return dict(kernel_rx_equals_tx_by_motor_bus=buses, disabled_replies=sum(replies),
                kernel_rx_outside_probe_log=info["tx"]-info["rx"],
                skipped_poll_slots=sum(b["skipped_slots"] for b in info["buses"]),
                max_feedback_gap_ms=max(m["max_feedback_gap_ms"] for m in motors),
                min_motor_hz=min(m["actual_rx_hz"] for m in motors), ticks=len(ticks))


if __name__=="__main__":
    root = Path(sys.argv[1])
    results = {name:audit(root,name) for name in ("normal","delay")}
    print(json.dumps(results,indent=2))
