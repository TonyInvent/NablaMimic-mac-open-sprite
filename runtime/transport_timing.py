"""Build offline propagation schedules from complete, zero-gain CAN traces."""
import csv
import hashlib
import json
from statistics import quantiles

from bridge import load_table, require


def fixed_profile(driver_ns):
    """Cap synthetic delays at the rise rehearsal's inclusive P99."""
    require(len(driver_ns) in (400,600) and all(type(v) is int and 0<v<20_000_000 for v in driver_ns),
            "Expected 400 or 600 timely rise driver groups")
    p99=quantiles(driver_ns,n=100,method="inclusive")[98]
    top=int(p99//2_000_000)
    ticks=sorted({0,top,*(t for t in (3,6) if t<top)})
    return dict(source="rehearsal",metric="oldest_feedback_to_last_driver_upper",
                groups=len(driver_ns),p99_ms=p99/1e6,max_ms=max(driver_ns)/1e6,
                above_p99=sum(t>p99 for t in driver_ns),fixed_ms=[2*t for t in ticks])


def measured_groups(path, inventory, count=400):
    frames={}
    with path.open() as f:
        for row in csv.DictReader(f):
            require(row["powered"]=="0","Expected an unpowered trace")
            if row["group"]!="1":
                continue
            stamp=int(row["feedback_ns"])
            begin=int(row["call_begin_ns"])-stamp
            end=int(row["hardware_received_ns"])-stamp
            require(stamp>0 and 0<begin<=end<20_000_000 and int(row["hardware_raw_ns"])>0,
                    "Bad or late TX timestamp")
            # Match the XSoma action TX audit's monotonic driver upper bound.
            sw=int(row["software_realtime_ns"])
            before=int(row["realtime_before_ns"])
            accepted=int(row["accept_ns"])
            delta=sw-before
            upper=int(row["call_end_ns"])+delta-stamp
            require(min(sw,before)>0 and stamp<=accepted<=stamp+begin and
                    accepted-stamp<=begin+delta<=upper<20_000_000 and upper>0,
                    "Invalid driver timestamp")
            group=frames.setdefault(int(row["sequence"]),{})
            key=row["interface"],int(row["motor_id"])
            require(key in inventory and key not in group,"Unexpected or duplicate endpoint")
            group[key]=stamp,begin,end,upper
    require(set(frames)==set(range(2,count+2)),"Incomplete TX sequence")
    early,late,driver=[],[],[]
    previous=0
    for seq in range(2,count+2):
        group=frames[seq]
        stamps,starts,ends,bounds=zip(*group.values())
        require(group.keys()==inventory and len(set(stamps))==1 and stamps[0]>previous,
                "Incomplete or incoherent TX group")
        previous=stamps[0]
        early.append(min(starts))
        late.append(max(ends))
        driver.append(max(bounds))
    return early,late,driver


def handoff_schedules_ns(root, rise_ticks=400):
    """Keep both group timing estimates in nanoseconds from the oldest feedback."""
    inventory={(m["interface"],int(m["can_id"])) for m in load_table("motors")}
    require(len(inventory)==31,"Expected 31 motor endpoints")
    traces=[]
    schedules={"first_send":[],"last_receipt":[]}
    # Rehearsal provides the rise timing. The second independent eight-second
    # record covers the handoff after the static supine actor would time out.
    for source in ("rehearsal","xsoma/normal"):
        count=rise_ticks if source=="rehearsal" else 400
        folder=root/source
        meta=json.loads((folder/"can.json").read_text())
        require(meta["passed"] and meta["motor_enable_attempts"]==0 and
                meta["coherent_action_groups"]==count and not meta["deadline_misses"] and
                len(meta["motors"])==31 and all(m["final_disabled"] for m in meta["motors"].values()),
                "Unverified disabled CAN trace")
        path=folder/"can.json.tx.csv"
        early,late,driver=measured_groups(path,inventory,count)
        schedules["first_send"].extend(early)
        schedules["last_receipt"].extend(late)
        traces.append(dict(source=source,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                           first_send_ns=early,last_receipt_ns=late,driver_upper_ns=driver))
    if rise_ticks==600:
        # A late stand can take up to 249+249+100 ticks to settle and hand off.
        # Reuse measured XSoma timings only beyond the 1,000 collected groups.
        for label in schedules:
            schedules[label].extend(traces[1][label+"_ns"][:200])
    return schedules,traces
