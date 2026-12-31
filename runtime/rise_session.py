"""Recovery, Xbox locomotion and Pocket Funk with the XSoma transport."""
import fcntl
import csv
import gc
from collections import deque
import json
import math
import os
from pathlib import Path
import select
import socket
import struct
import subprocess
import sys
import time
from contextlib import closing

import numpy as np

from bridge import Config, HERE, MODES, Native, require, sample
from feedback_geometry import ModelFeedback
from imu import Fusion, body_rotation, waist_rotation
from qualify_rise import REQUEST
from qualify_sling import child, clock, imu_stream
from qualify_xsoma import BUSES, TARGET, ZERO, prepare
from rise_preflight import neutral, read_neutral
import rise_loop
import qualified_start as qualification
import rise_schedule as rt
from shadow import HEADER, STATE_BYTES, TORQUE_STATE_BYTES, fresh, order_hash
from sling_feedback import LOCK, KCAN, can_snapshot, check_link, check_xbox
from xsoma_check import XSomaCheck
from wrist_feedback import WristFeedback, warning_sink
from motion_guard import MotionGuard, WaistRollGuard
from transport_timing import fixed_profile, handoff_schedules_ns
from operator_confirm import confirm_onsite

STOP=b"SPRT\x01\x00\x03\x00"
RESULT=struct.Struct("<QQBBH3d31d")  # tick, mode, settled, armed, dance frame, command, targets
CAN=HERE/"build/rise_can"


def read(path):
    return json.loads(path.read_text())


def save(path,record):
    path.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")


def save_history(path,cfg,history):
    """Write a bounded supervisor trace only after the device process exits."""
    with path.open("x",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["sample","feedback_ns","imu_ns","request_ns","feedback_phase","guard",
                         "connected","stop",*[n+"_rad" for n in cfg.motors],
                         *[n+"_rad_s" for n in cfg.motors],
                         *[n+"_feedback_nm" for n in cfg.motors],
                         "gyro_x","gyro_y","gyro_z","qw","qx","qy","qz",
                         *[n+"_requested_rad" for n in cfg.joints],
                         "stick_forward","stick_left","stick_yaw","lt","a",
                         "requested_phase","armed","dance_frame","vx","vy","yaw_rate"])
        for n,stamp,rx,phase,sensor,imu,pad,level,sent,target,action in history:
            writer.writerow([n,stamp,rx,sent,phase,level,pad.connected,pad.stop,*sensor,*imu,
                             *(target if target is not None else [""]*31),
                             *pad.axes,pad.lt,pad.a,*(action or [""]*6)])


def baseline(cfg,base):
    report=read(base/"report.json")
    geo=read(base/"geometry.json")
    require(report["capture_passed"] and report["disabled_observed"]==31 and
            not report["pose"]["motor_hard_exceptions"] and geo["passed"]==geo["samples"]==401,
            "Incomplete disabled baseline")
    rows=np.loadtxt(base/"state.csv",delimiter=",",skiprows=1)
    require(rows.shape==(401,75) and np.isfinite(rows).all(),"Bad baseline data")
    return rows[-1,3:72]


def model_worker(cfg):
    """Evaluate one numerical case in a fresh process without device access."""
    job=json.load(sys.stdin)
    start=np.asarray(job["initial"],dtype=np.float64)
    require(start.shape==(38,) and np.isfinite(start).all(),"Invalid simulation pose")
    case=rise_loop.run(cfg,start,job["delay"],transport=True,wrist_stop_10ms=True,
                       delays_ns=job["schedule"])
    json.dump(dict(index=job["index"],case=case),sys.stdout,allow_nan=False)


def parallel_models(cfg,initial,cases):
    """Keep CPU 5 for ORT's second inference thread. Return results in input order."""
    from concurrent.futures import ThreadPoolExecutor
    require(1<=len(cases)<=6,"Unexpected simulation count")
    # Two measured traces plus up to four fixed delays. Each CPU runs its
    # own queue so a sixth case never competes with a still-running case.
    lanes=min(5,len(cases))
    def evaluate(index):
        label,delay,schedule=cases[index]
        job=dict(index=index,initial=initial.tolist(),delay=delay,schedule=schedule)
        cmd=["taskset","-c",str(index%lanes),sys.executable,"-B",__file__,"--model-case",cfg.release]
        child=subprocess.run(cmd,input=json.dumps(job,allow_nan=False),text=True,
                             stdout=subprocess.PIPE,check=True,timeout=120,close_fds=True)
        response=json.loads(child.stdout)
        case=response["case"]
        require(response["index"]==index and type(case["passed"]) is bool and
                case["delay_ms"]==(2*delay if schedule is None else None) and
                (schedule is None or case["delays_ms"]==[t/1_000_000 for t in schedule]),
                f"Wrong simulation response for {label}")
        return case
    results=[None]*len(cases)
    def run_lane(cpu):
        for index in range(cpu,len(cases),lanes):
            results[index]=evaluate(index)
    with ThreadPoolExecutor(max_workers=lanes) as pool:
        list(pool.map(run_lane,range(lanes)))
    return results


def simulate(cfg,sensor,out,*,measured=False,parallel=False,timing_run=None):
    from motion_controller.simulation import Scene
    q=cfg.kin.joints(sensor[:31])
    initial=rise_loop.reconstruct(Scene(cfg.bundle),q,body_rotation(sensor[62:])).qpos.copy()
    results=[]
    schedules,traces=handoff_schedules_ns(timing_run or out, cfg.rise_ticks) if measured else ({},[])
    if timing_run is not None:
        require(traces==read(timing_run/"transport.json")["traces"],"Qualified timing data changed")
    cases=[(key,0,ns) for key,ns in schedules.items()]
    profile=None
    if measured:
        require(set(schedules)=={"first_send","last_receipt"} and
                [t["source"] for t in traces]==["rehearsal","xsoma/normal"],
                "Missing measured timing evidence")
        profile=fixed_profile(traces[0]["driver_upper_ns"])
        print("Rise driver P99 (ms)",profile["p99_ms"],"fixed cases (ms)",profile["fixed_ms"],
              "observed max (ms)",profile["max_ms"],flush=True)
    else:
        print("No fresh timing trace. Zero-delay baseline only.",flush=True)
    cases.extend(("fixed",ms//2,None) for ms in (profile["fixed_ms"] if measured else [0]))
    started=time.monotonic()
    if parallel:
        print(f"Checking {len(cases)} MuJoCo cases in parallel with this run's pose and timing.",flush=True)
        models=parallel_models(cfg,initial,cases)
    else:
        models=[rise_loop.run(cfg,initial,delay,transport=True,wrist_stop_10ms=True,delays_ns=ns)
                for _,delay,ns in cases]
    require(len(models)==len(cases)>0,"Incomplete simulation batch")
    for (label,delay,delays_ns),c in zip(cases,models):
        c["timing"]=label
        results.append(c)
        # A preview rejection already names the target. The closest feedback
        # axis can be an unrelated motor, so only display it for a feedback trip.
        axis_key={"Motor overspeed in simulation":"fastest",
                  "Measured motor hard limit in simulation":"closest"}.get(c["reason"])
        detail=c["events"] if c["passed"] else c.get("last",{}).get(axis_key,"")
        print("Model",label if delays_ns is not None else str(c["delay_ms"])+" ms",c["reason"],
              c.get("time_s"),detail,flush=True)
    summary=dict(rise_timeout_ticks=cfg.rise_ticks,device_access=False,passed=all(c["passed"] for c in results),cases=results,
                 parallel=parallel,model_wall_s=time.monotonic()-started,
                 wrist_stop_time_constant_ms=10,traces=traces,fixed_profile=profile,
                 measured_passed=all(c["passed"] for c in results if c["timing"]!="fixed") if measured else None,
                 fixed_passed=all(c["passed"] for c in results if c["timing"]=="fixed"),
                 assumptions=["Flat floor", "Zero initial velocity", "50 Hz held policy target",
                              "500 Hz ankle calculation", "Idealized motor response",
                              "Measured schedules concatenate two independent unpowered runs",
                              "First send and last TX receipt use recorded nanoseconds",
                              "Within a 2 ms step, weight old and new efforts at the same state by duration"])
    if measured and cfg.v2:
        summary["assumptions"].append("After tick 999 reuse walking timing groups for late settling only")
    save(out/"transport.json",summary)
    return summary["passed"]


class Rise:
    """Keep one native supervisor and its separate policy histories alive across transfers."""
    def __init__(self,cfg,ctrl,pd):
        from motion_controller.core import Pad
        self.cfg,self.ctrl,self.pd=cfg,ctrl,pd
        self.pad=Pad()
        self.model=ModelFeedback(cfg)
        self.waist_guard=WaistRollGuard(cfg)
        self.last=None
        self.events=[]

    def evaluate(self,i,sensor,pad=None):
        state=self.model.estimate(sensor,i==0)
        q=self.cfg.kin.joints(sensor[:31])
        if i==0:
            require(state["supine"],"Initial pose is not face up")
            self.last=q
        flags=[state[k] for k in ("supine","upright","stationary","hip_heel","hip_elbow")]
        waist=waist_rotation(body_rotation(sensor[62:]),q)
        result=self.ctrl.step(sample(sensor,waist,self.last,flags,self.pad if pad is None else pad,i,i/50))
        self.result=result
        mode=MODES[int(result.mode)]
        require(mode=="VELOCITY" or not any(result.command),"Velocity outside walking control")
        if not self.events or mode!=self.events[-1][1]:
            self.events.append([i,mode])
        target=self.waist_guard.apply(sensor,np.array(result.bounded),mode)
        self.pd.check(sensor,target)
        self.last=target
        return int(result.mode),bool(state["upright"] and state["stationary"]),target


def motion_request(tick,rx,state,imu,pad):
    return REQUEST.pack(tick,rx,state,*imu,*pad.axes,pad.lt,pad.a,pad.connected,pad.stop)


def motion_response(session,i,packet):
    from motion_controller.core import Pad
    seq,rx,data,*fields=REQUEST.unpack(packet)
    require(seq==i and not fields[-1],"Unexpected sequence or stop")
    stamp=HEADER.unpack_from(data)[4]
    fresh(min(rx,stamp),clock())
    sensor=np.r_[np.frombuffer(data,dtype="<f8",offset=32),fields[:7]]
    pad=Pad(tuple(fields[7:10]),*fields[10:])
    mode,settled,target=session.evaluate(i,sensor,pad)
    result=session.result
    fresh(min(rx,stamp),clock())
    return RESULT.pack(i,mode,settled,int(result.armed),int(result.frame),*result.command,*target)


def actor(cfg,fd):
    with socket.socket(fileno=fd) as pipe, Native(cfg) as ctrl, XSomaCheck(cfg) as pd:
        session=Rise(cfg,ctrl,pd)
        session.model.estimate(np.r_[cfg.kin.motors(np.zeros(31)),np.zeros(34),1.,0.,0.,0.])
        # Complete startup collection before advertising readiness.
        gc.collect()
        pipe.sendall(b"ready")
        i=0
        while True:
            packet=pipe.recv(REQUEST.size+1)
            if not packet:
                return
            pipe.sendall(motion_response(session,i,packet))
            i+=1


def command(cfg,out,path,powered):
    return [CAN,"--rise-session","--supermimic-commissioning","--tracked-startup",
            "--direct-policy-start","--coherent-action-send","--all-motors-disabled-confirmed",
            "--acknowledge-hardware-tx","NABLA_RISE_LOCAL_OPERATOR" if powered else "NABLA_RISE_ZERO_GAIN",
            *(["--policy-actuation"] if powered else []),"--config",out/"motors.tsv",
            "--kinematics-config",out/"kinematics.tsv","--joint-safety-config",out/"joints.tsv",
            "--cpu","2","--realtime-priority","50","--output",out/"can.json",
            "--ipc-socket",path,"--policy-joint-hash",str(order_hash(cfg.joints))]


class DeadlineTrace:
    """Bounded supervisor timing. No file access or logging in the control loop."""
    def __init__(self):
        self.current={}
        self.worst={}
        self.peak_ns=0
        self.pauses=deque(maxlen=16)
        self.started=None

    def collect(self,phase,details):
        if phase=="start":
            self.started=time.monotonic_ns()
        elif self.started is not None:
            self.pauses.append((self.started,time.monotonic_ns(),details["generation"]))
            self.started=None

    def begin(self,n,stamp,rx,now):
        self.current=dict(sample=n,feedback_ns=stamp,imu_ns=rx,received_ns=now,
                          received_cpu_ns=time.thread_time_ns())

    def mark(self,key,now):
        self.current[key]=now
        self.current[key+"_cpu"]=time.thread_time_ns()

    def finish(self):
        elapsed=self.current["validated_ns"]-self.current["feedback_ns"]
        if elapsed>self.peak_ns:
            self.peak_ns=elapsed
            self.worst=self.current

    def summary(self):
        return dict(last=self.current,worst_completed=self.worst,peak_validated_ns=self.peak_ns,
                    supervisor_gc_start_end_generation=list(self.pauses))


def drive(cfg,peer,pipe,sock,readings,xbox,q0,lease,info,powered,notify=None,*,history=None):
    guard=MotionGuard(cfg,info,notify,require_torque=True)
    if history is None:
        history=deque(maxlen=1000)
    timing=DeadlineTrace()
    gc.callbacks.append(timing.collect)
    try:
        return drive_loop(cfg,peer,pipe,sock,readings,xbox,q0,lease,info,powered,guard,history,timing)
    except Exception as exc:
        phase=info["events"][-1][1] if info["events"] else "STARTUP"
        guard.stop(info.get("states",0)+1,phase,str(exc)[:300])
        if history and history[-1][9] is None:
            history[-1][7]=guard.status["level"]
        raise
    finally:
        gc.callbacks.remove(timing.collect)
        info["timing"]=timing.summary()
        guard.status["recent_events"]=list(guard.events)


def drive_loop(cfg,peer,pipe,sock,readings,xbox,q0,lease,info,powered,guard,history,timing):
    motors,joints=map(order_hash,(cfg.motors,cfg.joints))
    kp,kd=cfg.drive["kp"],cfg.drive["kd"]
    n=0
    activity=info["xbox_motion"]=dict(armed_ticks=0,walking_ticks=0,dance_ticks=0,dances=0)
    old_stamp=0
    rx,imu=next(readings)
    while True:
        ready=select.select([sock,peer],[],[],.04)[0]
        require(ready,"Input timeout")
        if sock in ready:
            rx,imu=next(readings)
        if peer not in ready:
            continue
        rt.check_lease(lease)
        data=peer.recv(TORQUE_STATE_BYTES+1)
        n+=1
        require(len(data)==TORQUE_STATE_BYTES,"Missing or malformed CAN torque state")
        magic,version,kind,seq,stamp,order=HEADER.unpack_from(data)
        require((magic,version,kind,seq,order)==(b"SPRT",2,1,n,motors) and stamp>old_stamp,
                "CAN state sequence or order")
        old_stamp=stamp
        now=clock()
        timing.begin(n,stamp,rx,now)
        fresh(stamp,now)
        fresh(rx,now)
        pad=xbox()
        phase=info["events"][-1][1] if info["events"] else "STARTUP"
        if pad.stop:
            peer.sendall(STOP)
            info["stop"]="operator"
            guard.stop(n,phase,"operator")
            history.append([n,stamp,rx,phase,np.frombuffer(data,dtype="<f8",offset=32),
                            tuple(imu),pad,"operator_stop",None,None,None])
            return
        sensor=np.frombuffer(data,dtype="<f8",offset=32)
        row=[n,stamp,rx,phase,sensor,tuple(imu),pad,None,None,None,None]
        history.append(row)
        # Feedback belongs to the previously committed target.
        guard.observe(sensor[:62],n,stamp,phase,torque=sensor[62:])
        if n==1:
            target=cfg.kin.joints(sensor[:31])
            root=body_rotation(imu)
            require(pad.connected and neutral(xbox,pad) and np.max(abs(target-q0))<=.003 and
                    min(root[2,0],waist_rotation(root,target)[2,0])>=np.cos(np.pi/12),
                    "Pose or controller changed after preflight")
        else:
            if not pad.connected:
                info["missing_pad_samples"]+=1
            # Keep the actor ABI and trained observation dimensions unchanged.
            state=HEADER.pack(magic,1,kind,seq,stamp,order)+data[HEADER.size:STATE_BYTES]
            request=motion_request(n-2,rx,state,imu,guard.requests(pad))
            timing.mark("worker_request_ns",clock())
            pipe.sendall(request)
            response=pipe.recv(RESULT.size+1)
            timing.mark("worker_reply_ns",clock())
            i,mode,settled,armed,frame,vx,vy,yaw,*target=RESULT.unpack(response)
            require(i==n-2 and mode<len(MODES) and settled in (0,1) and armed in (0,1),"Actor sequence")
            velocity=(vx,vy,yaw)
            require(all(map(math.isfinite,velocity)) and
                    (MODES[mode]=="VELOCITY" or not (armed or any(velocity))),"Invalid motion state")
            row[10]=(MODES[mode],armed,frame,*velocity)
            activity["armed_ticks"]+=armed
            activity["walking_ticks"]+=int(any(velocity))
            if MODES[mode]=="DANCE":
                activity["dance_ticks"]+=1
                activity["dances"]+=int(frame==1)
            if not info["events"] or info["events"][-1][1]!=MODES[mode]:
                info["events"].append([i,MODES[mode]])
        timing.mark("preview_begin_ns",clock())
        cfg.check_preview(target, sensor[:31])
        timing.mark("validated_ns",clock())
        stamp_out=clock()
        fresh(min(stamp,rx),stamp_out)
        peer.sendall(TARGET.pack(b"SPRT",1,2,n,stamp_out,joints,n,*target,*ZERO,
                                 *(ZERO if n==1 else kp),*(ZERO if n==1 else kd),*ZERO))
        timing.finish()
        row[7:10]=guard.status["level"],stamp_out,target
        info["states"]=n
        if n>1:
            guard.finish_frame(n,stamp,MODES[mode],settled,pad)
        if not powered and n==cfg.rise_ticks+1:
            # Disabled feedback stays supine. Stop before the next static rise timeout.
            info["stop"]="disabled preview complete"
            return


def transport(cfg,pipe,xbox,q0,lease,out,info,powered,history,deadline=None):
    path=os.path.relpath(out/"s")
    with socket.socket(socket.AF_CAN,socket.SOCK_RAW,socket.CAN_RAW) as sock, Fusion("supine") as fusion:
        readings=imu_stream(sock,fusion,info["imu"])
        _,imu=next(readings)
        require(body_rotation(imu)[2,0]>=np.cos(np.pi/12),"IMU not face up")
        read_neutral(xbox)
        if powered:
            require(info.get("onsite",{}).get("dry_run") is False and
                    not any(xbox.buttons.values()),"Onsite confirmation missing or Xbox not idle")
            check_request(deadline)
        info["transport_requested"]=True
        with warning_sink(info) as notify, (out/"can.log").open("x") as log, subprocess.Popen(
                command(cfg,out,path,powered),stdout=log,stderr=log,stdin=subprocess.DEVNULL) as can:
            end=clock()+3000000000
            while not Path(path).exists():
                require(can.poll() is None and clock()<end,"CAN startup failed")
                next(readings)
            info["can"]=rt.can_layout(can.pid)
            with socket.socket(socket.AF_UNIX,socket.SOCK_SEQPACKET) as peer, rt.supervisor_window(info):
                peer.settimeout(.25)
                peer.connect(path)
                pid,uid,_=struct.unpack("3i",peer.getsockopt(socket.SOL_SOCKET,socket.SO_PEERCRED,12))
                require((pid,uid)==(can.pid,os.geteuid()),"Wrong CAN peer")
                drive(cfg,peer,pipe,sock,readings,xbox,q0,lease,info,powered,notify,history=history)
                if not powered and info["stop"]=="disabled preview complete":
                    # Wait for the last group to commit before requesting the normal stop.
                    require(len(peer.recv(TORQUE_STATE_BYTES+1))==TORQUE_STATE_BYTES,"Incomplete preview")
                    peer.sendall(STOP)
                can.wait(timeout=5)
    c=read(out/"can.json")
    require(can.returncode==0 and c["passed"] and c["rise_session"] and
            c["motor_enable_attempts"]==(31 if powered else 0) and
            len(c["motors"])==31 and all(m["final_disabled"] and m["drive_fault"] is None
                                        for m in c["motors"].values()),
            "Missing successful stop and disabled readback")
    verify_load_profile(cfg,c)
    if not powered:
        require({name for name,m in c["motors"].items() if m.get("rise_wrist")} ==
                set(WristFeedback.names),"Unexpected CAN wrist profile")
        require(info["stop"]=="disabled preview complete" and c["coherent_action_groups"]==cfg.rise_ticks and
                not c["deadline_misses"] and c["policy_target_count"]==cfg.rise_ticks+1,"Incomplete disabled rehearsal")


HIP_MOTORS = frozenset(f"{side}_hip_{axis}_motor" for side in ("left","right")
                       for axis in ("pitch","roll","yaw"))


def record_hip_saturation(info,can_report):
    """Retain full-rate native events even if the 50 Hz snapshot missed the peak."""
    alerts=info["can_hip_saturation"]={}
    for name,m in can_report["motors"].items():
        if name in HIP_MOTORS and m.get("feedback_torque_full_scale_samples",0):
            alerts[name]=dict(samples=m["feedback_torque_full_scale_samples"],
                              episodes=m["fault_manager"]["warning_episodes"],
                              first_raw=m["first_torque_excursion_raw"],
                              first_rx_ns=m["first_torque_excursion_rx_monotonic_ns"])
    return alerts


def verify_load_profile(cfg,can_report):
    """Validate the CAN reader's per-motor load handling in the rehearsal."""
    motors=can_report["motors"]
    expected=set(WristFeedback.names) if cfg.v2 else set()
    hips=HIP_MOTORS if cfg.v2 else frozenset()
    require(set(motors)==set(cfg.motors) and hips.issubset(motors) and
            all(m.get("fault_manager",{}).get("local_wrist") is (n in expected)
                and m["fault_manager"].get("hip_status_only") is (n in hips)
                and m["fault_manager"].get("first_stop") is None for n,m in motors.items()) and
            all(m.get("feedback_torque_observe_only") is (n in expected or n in hips)
                for n,m in motors.items()),"Unexpected CAN load profile")
    for n in hips:
        m=motors[n]
        require(m.get("commissioning_torque_cap_nm")==36.0 and
                abs(m.get("feedback_torque_cap_nm",0)-(28.-28./4095.))<1e-6,
                "Unexpected hip command or telemetry cap")
    for n in expected:
        m=motors[n]
        require(m.get("monitor_wrist_load") and m.get("feedback_torque_cap_nm")==3.0 and
                m.get("commissioning_torque_cap_nm")==2.7,"Unexpected wrist command or telemetry cap")
    if cfg.v211:
        for side in ("left","right"):
            m=motors[f"{side}_wrist_yaw_motor"]
            require(m.get("monitor_wrist_load") and m.get("commissioning_torque_cap_nm")==3.,
                    "Unexpected wrist yaw command cap")


def record_drive_faults(info,can_report):
    """Keep drive evidence separate from supervisor limits and operator stops."""
    faults={name:m["drive_fault"] for name,m in can_report["motors"].items()
            if m.get("drive_fault") is not None}
    info["drive_faults"]=faults
    if faults:
        info["passed"]=False
        info["first_drive_fault_axis"]=min(faults,key=lambda name:faults[name]["observed_monotonic_ns"])
    return faults


def record_wrist_load(info,can_report):
    """Report brief CAN peaks without treating them as sustained 50 Hz loads."""
    alerts=info["can_wrist_over_rated"]={}
    for name,m in can_report["motors"].items():
        if m.get("monitor_wrist_load") and m["wrist_over_rated_samples"]:
            alerts[name]=dict(peak_signed_nm=m["wrist_peak_signed_nm"],rated_nm=m["wrist_rated_nm"],
                              samples=m["wrist_over_rated_samples"],episodes=m["wrist_over_rated_episodes"])
    return alerts


def check_request(deadline):
    require(sys.stdin.isatty() and sys.stdout.isatty(),"Interactive operator terminal required")
    require(deadline is not None and time.monotonic()<deadline,"Stale rehearsal")


def trial(cfg,sensor,out,powered,*,deadline=None):
    from xbox import Xbox
    out.mkdir()
    prepare(cfg,out)
    q0=cfg.kin.joints(sensor[:31])
    info=dict(powered=powered,walking_policy=cfg.walking_policy,
              ankle_geometry=cfg.kin.geometry,
              imu={},lease={},events=[],states=0,missing_pad_samples=0,passed=False)
    history=deque(maxlen=1000)
    try:
        with closing(Xbox("/dev/input/js0")) as xbox:
            info["xbox"]=check_xbox(xbox)
            if powered:
                check_request(deadline)
                info["onsite"]=confirm_onsite(xbox,deadline,dry_run=False)
                check_request(deadline)
                print("Onsite confirmation received. Remain clear during calibration and rise.",flush=True)
            links=can_snapshot()
            for bus in BUSES:
                check_link(bus,links)
            require(Path("/sys/module/kcan/srcversion").read_text().strip()==KCAN,"Unexpected KCAN")
            a,b=socket.socketpair(socket.AF_UNIX,socket.SOCK_SEQPACKET)
            cmd=["taskset","-c","4",sys.executable,"-B",__file__,"--worker",cfg.release,str(b.fileno())]
            with a,b,rt.lease(info["lease"]) as lease, child(cmd,pass_fds=(b.fileno(),)) as proc:
                b.close()
                a.settimeout(15)
                require(a.recv(64)==b"ready","Rise worker startup")
                a.settimeout(.025)
                gc.collect()
                rt.configure_compute(proc.pid,info)
                transport(cfg,a,xbox,q0,lease,out,info,powered,history,deadline)
                a.close()
            require(proc.returncode==0,"Actor failed")
        info["passed"]=True
    finally:
        if history:
            try:
                save_history(out/"supervisor.csv",cfg,history)
                info["history_samples"]=len(history)
            except (OSError,ValueError,csv.Error) as exc:
                info["history_error"]=str(exc)
        try:
            if (out/"can.json").exists():
                c=read(out/"can.json")
                faults=record_drive_faults(info,c)
                info["fault_manager"]={n:m["fault_manager"] for n,m in c["motors"].items()
                                       if "fault_manager" in m}
                info["native_errors"]=c["errors"]
                print("Enable attempts",c["motor_enable_attempts"],"disabled readbacks",
                      sum(m["final_disabled"] for m in c["motors"].values()),"errors",c["errors"],flush=True)
                for name,f in faults.items():
                    print("CAN fault",name,f["reason"],f["interface"],f["first_payload_hex"],flush=True)
                for name,event in record_hip_saturation(info,c).items():
                    print("WARNING CAN hip torque feedback saturated",name,event,flush=True)
                for name,event in record_wrist_load(info,c).items():
                    print("WARNING CAN wrist torque above rating",name,event,flush=True)
            elif powered and info.get("transport_requested"):
                print("No final CAN report. Disabled state is unconfirmed.",file=sys.stderr,flush=True)
            elif powered:
                print("Start cancelled before transport. No enable requested.",file=sys.stderr,flush=True)
        finally:
            save(out/"session.json",info)


def check_start_pose(cfg,sensor,base,out):
    deadline=qualification.deadline(base)
    require((out/"capture.log").read_text().splitlines().count(str(base.resolve()))==1,
            "Live capture does not match this startup")
    run,reference=qualification.verified(cfg.release)
    saved=baseline(cfg,reference)
    match=qualification.same_pose(cfg,sensor,saved)
    save(out/"start-check.json",dict(qualification=str(run),capture=str(base),
                                     matching_pose=match))
    print(f"Qualification {run.name} verified. Live pose, Xbox and 31 disabled drives checked.",flush=True)
    if not match:
        print("Pose changed. Checking this pose using qualified timing traces.",flush=True)
        require(simulate(cfg,sensor,out,measured=True,parallel=True,timing_run=run),
                "Predicted feedback trip for current pose. Start blocked.")
    return deadline


def main(cfg,mode,base,out):
    require(mode in ("--check","--check-operator","--qualify","--qualify-stop10","--start"),"Unexpected operation")
    if mode=="--check-operator":
        from xbox import Xbox
        require(sys.stdin.isatty() and sys.stdout.isatty(),"Interactive operator terminal required")
        with closing(Xbox("/dev/input/js0")) as xbox:
            check_xbox(xbox)
            evidence=confirm_onsite(xbox,time.monotonic()+30,dry_run=True)
        save(out/"operator-check.json",evidence)
        print("Xbox operator check passed. No CAN access. No authorization retained.")
        return 0
    sensor=baseline(cfg,base)
    if mode=="--check":
        prepare(cfg,out)
        with Native(cfg) as ctrl, XSomaCheck(cfg) as pd:
            session=Rise(cfg,ctrl,pd)
            rows=np.loadtxt(base/"state.csv",delimiter=",",skiprows=1)
            for i in range(cfg.rise_ticks):
                session.evaluate(i,rows[min(i,len(rows)-1),3:72])
            require(session.events==[[0,"RISE"]] and pd.calls==cfg.rise_ticks,"Static capture mismatch")
            print(cfg.rise_ticks,"static rise predictions passed final target checks",flush=True)
        if not simulate(cfg,sensor,out):
            print("Feedback guard predicted during rise. Do not start.",file=sys.stderr)
            return 2
        return 0
    require(os.geteuid()!=0 and sys.stdin.isatty() and sys.stdout.isatty() and
            os.sched_getaffinity(0)=={3} and read(base/"report.json")["boot"]==
            Path("/proc/sys/kernel/random/boot_id").read_text().strip(),"Operator preflight")
    with LOCK.open("r+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if mode!="--start":
            for tag in ("normal","delay"):
                prior=read(out/"xsoma"/tag/"report.json")
                require(prior["passed"] and prior["attempts"]==0 and prior["disabled"]==31 and
                        prior["tx"]["passed"] and prior["mode"]=="--poll-disabled","Incomplete XSoma preflight")
            trial(cfg,sensor,out/"rehearsal",False)
            if not simulate(cfg,sensor,out,measured=True,parallel=True):
                print("Disabled rehearsal complete. Predicted feedback trip. Start blocked.",file=sys.stderr)
                return 2
            if mode=="--qualify" and (cfg.toe_v1 or cfg.landing_phase):
                qualification.publish(out,base,cfg.release)
            print("Rehearsal complete. No powered start requested.")
            return 0
        deadline=check_start_pose(cfg,sensor,base,out)
        # The interactive terminal may be remote. The separate physical
        # confirmation must come from the verified controller on this Jetson.
        check_request(deadline)
        print("Xbox walk and dance after rise. Center sticks and release LT before arming.")
        print("Hold LT to walk, release to brake. Hold A at rest for 2 s to dance. LB+RB for 1 s disables.")
        print("Proceed only on battery with the robot face up, clear area, fall protection and a tested cutoff.")
        print("A fresh onsite Xbox Menu confirmation is also required. No automatic restart.")
        print(f"Live check expires in {int(deadline-time.monotonic())} s, including Xbox confirmation and calibration.")
        require(input("Type RISE BATTERY to request this single test: ")=="RISE BATTERY","Cancelled")
        check_request(deadline)
        qualification.deadline(base)
        trial(cfg,sensor,out/"active",True,deadline=deadline)
    return 0


if __name__=="__main__":
    cfg=Config(sys.argv[2])
    if sys.argv[1]=="--model-case":
        model_worker(cfg)
    elif sys.argv[1]=="--worker":
        actor(cfg,int(sys.argv[3]))
    else:
        sys.exit(main(cfg,sys.argv[1],Path(sys.argv[3]),Path(sys.argv[4])))
