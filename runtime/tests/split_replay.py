"""Run the two clocks on saved sensor data. No live bus or drive access."""
import csv
import ctypes as ct
import json
import os
from pathlib import Path
import sys
import threading
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bridge import Config, HERE, Native, load_table, require, sample
from feedback_geometry import ModelFeedback
from imu import body_rotation, waist_rotation
from rise_schedule import actor_layout, lease, check_lease
from sling_feedback import decode
from xsoma_check import XSomaCheck


def inputs(folder):
    info=json.loads((folder/"report.json").read_text())
    require(info["capture_passed"] and info["disabled_observed"]==31 and
            info["observer"]["passed"] and info["observer"]["trial"]=="normal",
            "Need a successful disabled normal capture")
    data=np.loadtxt(folder/"state.csv",delimiter=",",skiprows=1)
    require(data.shape==(401,75) and np.isfinite(data).all(),"Invalid capture")
    table=load_table("motors")
    ts=[[] for _ in table]
    values=[[] for _ in table]
    with (folder/"can.csv").open() as f:
        for row in csv.DictReader(f):
            j=int(row["motor_index"])
            require(0<=j<31,"Unknown motor")
            ts[j].append(int(row["monotonic_ns"]))
            values[j].append(decode(row["payload_hex"],table[j])[:2])
    # Each group uses its recorded receipt instant. Never look ahead to find
    # the closest sample, even if it is only a few microseconds in the future.
    source=data[:400,:3].astype(np.int64)
    ages=source[:,2]-source[:,:2].min(axis=1)
    times=(source[:,2,None]+2_000_000*np.arange(10,dtype=np.int64)).ravel()
    samples=np.repeat(data[:400,3:72],10,axis=0)
    motor_age=np.zeros(len(times),dtype=np.int64)
    for j in range(31):
        stamps=np.array(ts[j],dtype=np.int64)
        require(len(stamps)>0 and (np.diff(stamps)>=0).all(),"Invalid CAN sequence")
        index=np.searchsorted(stamps,times,side="right")-1
        require(index.min()>=0,"No first sample")
        samples[:,[j,j+31]]=np.asarray(values[j])[index]
        motor_age=np.maximum(motor_age,times-stamps[index])
    require(0<=ages.min() and max(ages.max(),motor_age.max())<20_000_000,"Stale source data")
    return data,ages,samples,motor_age


def library():
    lib=ct.CDLL(str(HERE/"build/split.so"))
    ptr=ct.c_void_p
    lib.split_new.argtypes=[ct.c_int]
    lib.split_new.restype=ptr
    lib.split_free.argtypes=[ptr]
    lib.split_free.restype=None
    lib.split_submit.argtypes=[ptr,ct.c_int,ptr]
    lib.split_consume.argtypes=[ptr,ptr,ct.c_size_t,ptr,ct.c_int64,ptr,ptr,ptr,ptr]
    lib.split_error.restype=ct.c_char_p
    return lib


def stats(v):
    return dict(zip(("median","p99","max"),np.percentile(v,[50,99,100]).tolist())) if len(v) else {}


def trial(cfg, inputs, dest, fault):
    from motion_controller.core import Pad
    data,ages,samples,motor_age=inputs
    lib=library()
    count=400 if fault=="normal" else 150
    advance=1000
    if fault=="motor":
        motor_age=motor_age.copy()
        motor_age[advance]=20_000_000
    trace=np.zeros((count*10,8))
    trace[:,2]=-1
    model=ModelFeedback(cfg)
    model.estimate(data[0,3:72],True)
    failures=[]
    elapsed=[]
    rejected=None
    with Native(cfg) as actor, XSomaCheck(cfg) as pd:
        layout=actor_layout(os.getpid(),2)
        queue=lib.split_new(count)
        require(queue,"Cannot allocate replay queue")
        origin=time.monotonic_ns()+200_000_000

        def inner():
            if lib.split_consume(queue,cfg.profile.ctypes.data,cfg.profile.nbytes,pd.handle,
                                 origin,samples.ctypes.data,ages.ctypes.data,
                                 motor_age.ctypes.data,trace.ctypes.data):
                failures.append(lib.split_error().decode())

        worker=threading.Thread(target=inner)
        worker.start()
        try:
            for i,row in enumerate(data[:count]):
                due=origin+20_000_000*i
                time.sleep(max(0,due-time.monotonic_ns())/1e9)
                sensor=row[3:72]
                q=cfg.kin.joints(sensor[:31])
                waist=waist_rotation(body_rotation(sensor[62:]),q)
                state=model.estimate(sensor,i==0)
                flags=[state[k] for k in ("supine","upright","stationary","hip_heel","hip_elbow")]
                out=actor.step(sample(sensor,waist,q,flags,Pad(tuple(row[-3:])),i,i/50))
                require(out.mode==0,"Expected rise policy")
                if fault=="delay" and i==100:
                    time.sleep(.060)
                status=lib.split_submit(queue,i,out.target)
                elapsed.append(float(time.monotonic_ns()-due+ages[i])/1e6)
                if status:
                    rejected=i
                    break
        finally:
            worker.join()
            lib.split_free(queue)
    require(not failures,str(failures))
    columns="wake_ms,source_age_ms,state,compute_ms,finish_ms,margin_rad,peak_nm,sequence"
    np.savetxt(dest/(fault+".csv"),trace,delimiter=",",header=columns,fmt="%.9g")
    active=trace[:,2]>=0
    expired=trace[:,2]==2
    fresh=trace[:,2]==1
    first_block=int(active.sum())
    require(not active[first_block:].any(),"Unexpected recovery after blocking")
    accepted=np.unique(trace[fresh,7]).astype(int)
    expected=400 if fault=="normal" else 100
    cause={-1:"blocked",-2:"slot",-3:"motor",-4:"deadline"}[int(trace[first_block,2])] if not active.all() else None
    good=(np.array_equal(accepted,np.arange(expected)) and np.all(trace[active,5]>0)
          and np.all(trace[fresh,1]+trace[fresh,3]<20))
    if fault=="normal":
        good &= rejected is None and active.all() and max(elapsed)<20
    else:
        good &= rejected==100 and (first_block==advance and cause=="motor" if fault=="motor"
                                   else advance<=first_block<=advance+10 and cause=="deadline")
    return dict(passed=bool(good),actor=layout,inner_cpu=2,actor_ms=stats(elapsed[:expected]),
                accepted=len(accepted),fresh_steps=int(fresh.sum()),hold_steps=int((trace[:,2]==0).sum()),
                discarded_at_expiry=int(expired.sum()),block_reason=cause,
                blocked_steps=int((~active).sum()),first_block=first_block if not active.all() else None,
                rejected=rejected,rejected_age_ms=elapsed[-1] if rejected is not None else None,
                wake_ms=stats(trace[:,0]),compute_ms=stats(trace[active,3]),finish_ms=stats(trace[active,4]),
                minimum_margin_rad=float(trace[active,5].min()) if active.any() else None)


if __name__=="__main__":
    cfg=Config(sys.argv[1])
    source,dest=map(Path,sys.argv[2:])
    dest.mkdir(exist_ok=False)
    captured=inputs(source)
    result=dict(scope="disabled capture replay",motor_io=False,drive_authorization=False,
                source=source.name,frequency={},trials={})
    with lease(result["frequency"]) as token:
        for fault in ("normal","delay","motor"):
            check_lease(token)
            report=trial(cfg,captured,dest,fault)
            print(fault,report,flush=True)
            result["trials"][fault]=report
    result["passed"]=all(t["passed"] for t in result["trials"].values())
    (dest/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    if not result["passed"]:
        raise SystemExit(2)
