"""Audit raw disabled motor replies and measured margins independently of 50 Hz sampling."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bridge import load_table, require


def audit(root):
    rows = load_table("motors")
    meta = json.loads((root/"can.json").read_text())
    lo = np.full(len(rows),np.inf)
    hi = -lo.copy()
    count = np.zeros(len(rows),int)
    with (root/"can.csv").open() as f:
        for raw in csv.DictReader(f):
            j = int(raw["motor_index"])
            require(0<=j<len(rows),"Bad motor index")
            m = rows[j]
            payload = bytes.fromhex(raw["payload_hex"])
            require(len(payload)==8 and payload[0]==int(m["can_id"]), "Wrong ID or drive not disabled")
            require(int(raw["software_timestamp_ns"])>0 and int(raw["hardware_timestamp_ns"])>0,
                    "Missing timestamp")
            q0,q1 = float(m["position_min_rad"]),float(m["position_max_rad"])
            x = q0+(q1-q0)*int.from_bytes(payload[1:3],"big")/65535
            lo[j],hi[j] = min(lo[j],x),max(hi[j],x)
            count[j] += 1
    require(len(rows)==len(meta["motors"])==31 and meta["enable_attempts"]==0 and
            meta["nonzero_gain_or_feedforward_tx"]==meta["state_socket_reverse_bytes"]==0,
            "Transport invariants")
    result = []
    for j,m in enumerate(rows):
        entry = meta["motors"][j]
        require(m["motor_name"]==entry["name"] and count[j]==entry["rx"]>0,"Incomplete replies")
        a,b = float(m["hard_position_min_rad"]),float(m["hard_position_max_rad"])
        c,d = float(m["soft_position_min_rad"]),float(m["soft_position_max_rad"])
        margin = min(lo[j]-a,b-hi[j])
        result.append(dict(motor=m["motor_name"],bus=m["interface"],id=int(m["can_id"]),
                           disabled_replies=int(count[j]),min_rad=lo[j],max_rad=hi[j],hard_low_rad=a,
                           hard_high_rad=b,hard_margin_rad=margin,hard_margin_deg=np.degrees(margin),
                           soft_margin_rad=min(lo[j]-c,d-hi[j]),max_gap_ms=entry["max_feedback_gap_ms"]))
    result.sort(key=lambda row:row["hard_margin_rad"])
    with (root/"raw_limits.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(result[0]))
        w.writeheader()
        w.writerows(result)
    print(dict(replies=int(count.sum()),hard_violations=sum(r["hard_margin_rad"]<0 for r in result),
               soft_violations=sum(r["soft_margin_rad"]<0 for r in result),
               worst_gap_ms=max(r["max_gap_ms"] for r in result),closest=result[0]))
    for r in result:
        if "wrist" in r["motor"] or r["hard_margin_rad"]<0:
            print(r["motor"],r["min_rad"],r["max_rad"],r["hard_margin_deg"])


if __name__=="__main__":
    audit(Path(sys.argv[1]))
