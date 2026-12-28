"""Connect Nabla rise to the pinned XSoma zero-gain commissioning process."""
import csv
import fcntl
import json
import os
from pathlib import Path
import select
import shutil
import socket
import struct
import subprocess
import sys
import time

import numpy as np

from bridge import Config, require, verify
from capture_supine import tilt
from imu import Fusion, body_rotation, waist_rotation
from qualify_rise import REQUEST, DRY_PREVIEW, FAULT_TICK, worker
from qualify_sling import child, clock, imu_stream
from replay import stats
from rise_preflight import read_neutral
import rise_schedule as rt
from shadow import HEADER, fresh, order_hash
from sling_feedback import LOCK, SETUP, POCKET, KCAN, can_snapshot, check_link, check_xbox
from wrist_feedback import WristFeedback

XS = Path.home()/"xsoma-opensprite/swing-1000-v2"
BUILD = XS/"sim2real/build/jetson253"
CAN = BUILD/"build/sprite_can_shadow"
AUDIT = XS/"runtime/tools/action_tx_audit.py"
PROFILE = BUILD/"trial-WobMJO/disabled"
TABLES = {
    "joints.tsv":"850bfefb763eee4666129a269fac5d68c7be6dd23df085bb00a88ece30e6c56b",
    "kinematics.tsv":"9b47255137997ae1f0da2845be8b8548dae537c1658741469ffe9d3c6ab38cc9",
    "motors.tsv":"20436269e374ca5671ba6dc439f1611dfee33789b93812590804cfd2cdcf21d4",
}
TARGET = struct.Struct("<4sHHQQQQ155d")
ZERO = (0.,)*31
BUSES = ("spriteimu0","kcan1","kcan2","kcan3","kcan4")
RISE_MOTORS_SHA = "cf225ddaee1ab8d5cef9b25193bae1aeab70311b2f892a4762c3645568235782"
V2_JOINTS_SHA = "7c65565811f7bc429da21aa011743f704888a373d113cf4f72969d59ea962736"


def install_v2_gains(cfg, joints, path):
    """Set the ten retrained axes on the verified session copy only."""
    wrist = (8., .35, 3.) if cfg.v211 else (10., .5, 3.)
    axes = {"shoulder_yaw": (30., 1.2, 12.5), "elbow": (30., 1.2, 12.5),
            **{f"wrist_{axis}": wrist for axis in ("yaw", "pitch", "roll")}}
    for side in ("left", "right"):
        for axis, expected in axes.items():
            name = f"{side}_{axis}_joint"
            i = cfg.joints.index(name)
            actual = tuple(float(cfg.p[key][i]) for key in ("kp", "kd", "effort"))
            require(actual == expected, f"Unexpected v2 profile for {name}")
            joints[i]["kp_max"], joints[i]["kd_max"] = (str(float(cfg.drive[key][i])) for key in ("kp", "kd"))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(joints[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(joints)
    verify(path, V2_JOINTS_SHA)


def apply_feedback_profile(cfg, path):
    """Use the project feedback bounds on a verified per-session XSoma copy."""
    verify(path,TABLES["motors.tsv"])
    with path.open() as f:
        rows=list(csv.DictReader(f,delimiter="\t"))
    require([m["motor_name"] for m in rows]==cfg.motors,"XSoma motor order mismatch")
    for i,m in enumerate(rows):
        if m["motor_name"] in WristFeedback.names:
            # DM-J3507-2EC (48 V). Only the measured feedback threshold changes.
            require(float(m["rated_torque_nm"])==0.8 and
                    float(m["mechanical_peak_torque_nm"])==3.0 and
                    float(m["feedback_torque_cap_nm"])==2.7,
                    "Unexpected wrist torque profile")
            m["feedback_torque_cap_nm"]=m["mechanical_peak_torque_nm"]
            for key,bound,sign in (("hard_position_min_rad",cfg.hard_low[i],-1),
                                   ("hard_position_max_rad",cfg.hard_high[i],1)):
                expected=sign*np.deg2rad(50)
                require(abs(bound-expected)<1e-12,"Unexpected wrist feedback bound")
                m[key]=str(float(bound))
        if m["motor_name"] in ("left_hip_yaw_motor","right_hip_yaw_motor","waist_roll_motor"):
            m["deployment_velocity_max_rad_s"]=str(float(cfg.speed[i]))
        require(float(m["deployment_velocity_max_rad_s"])==cfg.speed[i],
                "XSoma motor feedback speed mismatch")
        require((float(m["soft_position_min_rad"]),float(m["soft_position_max_rad"]),
                 float(m["hard_position_min_rad"]),float(m["hard_position_max_rad"]))==
                (cfg.motor_low[i],cfg.motor_high[i],cfg.hard_low[i],cfg.hard_high[i]),
                "XSoma motor angle mismatch")
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter="\t",lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    verify(path,RISE_MOTORS_SHA)
    return rows


def prepare(cfg, out):
    verify(CAN,"a9bcc8521ec732f17fe7b905ee71e19315fa372da3465094006348fa9f077f5b")
    verify(AUDIT,"79371a8a147b15f02c616367fa55fe5cc2c58c4ae5aebc998819602ad24e3bb8")
    for name,sha in TABLES.items():
        shutil.copyfile(PROFILE/name,out/name)
        verify(out/name,sha)
    motors=apply_feedback_profile(cfg,out/"motors.tsv")
    require([m["motor_name"] for m in motors]==cfg.motors and
            np.array_equal(cfg.rated_torque,[float(m["rated_torque_nm"]) for m in motors]),
            "XSoma motor order or rated torque mismatch")
    with (out/"joints.tsv").open() as f:
        joints=list(csv.DictReader(f,delimiter="\t"))
    require([j["joint_name"] for j in joints]==cfg.joints,"XSoma joint order")
    if cfg.v2:
        install_v2_gains(cfg, joints, out/"joints.tsv")
    for key in ("kp","kd"):
        require(np.array_equal(cfg.drive[key],[float(j[key+"_max"]) for j in joints]),"XSoma gain mismatch")


def command(cfg, out, path):
    return [CAN,"--supermimic-commissioning","--tracked-startup","--direct-policy-start",
            "--coherent-action-send","--acknowledge-hardware-tx","ZERO_GAIN_SUPERMIMIC_WRITEBACK",
            "--all-motors-disabled-confirmed","--config",out/"motors.tsv",
            "--kinematics-config",out/"kinematics.tsv","--joint-safety-config",out/"joints.tsv",
            "--duration","8","--cpu","2","--realtime-priority","50","--output",out/"can.json",
            "--ipc-socket",path,"--policy-joint-hash",str(order_hash(cfg.joints))]


TIMING_FIELDS=("sequence","feedback_ns","state_rx_ns","input_ready_ns","request_ns",
               "worker_rx_ns","model_ready_ns","worker_done_ns","worker_cpu_ns",
               "minor_faults","major_faults","voluntary_switches","involuntary_switches",
               "reply_ns","target_ns","policy_ms","supervisor_cpu_ns")


def save_timing(info,out):
    """Persist partial and completed rows after transport closes, including failed runs."""
    rows=info.pop("_timing",[])
    if not rows:
        return
    with (out/"stage-timing.csv").open("x",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(TIMING_FIELDS)
        writer.writerows(rows)
    info["timing_rows"]=len(rows)
    completed=[r for r in rows if r[14] is not None]
    if completed:
        row=max(completed,key=lambda r:r[14]-r[1])
        info["longest_feedback_to_target"]=dict(zip(TIMING_FIELDS,row))


def steps(cfg, actor, source, send, trial, info, q0):
    motor_hash,joint_hash=map(order_hash,(cfg.motors,cfg.joints))
    kp,kd=cfg.drive["kp"],cfg.drive["kd"]
    metrics=[]
    rows=info["_timing"]=[]
    for n in range(1,402):
        data,rx,imu,pad,*arrival=next(source)
        inputs=clock()
        cpu_start=time.thread_time_ns()
        magic,v,kind,seq,stamp,h=HEADER.unpack_from(data)
        row=[n,stamp,arrival[0] if arrival else inputs,inputs]+[None]*13
        rows.append(row)
        require(len(data)==528 and (magic,v,kind,seq,h)==(b"SPRT",1,1,n,motor_hash),"XSoma state ABI")
        now=clock()
        fresh(rx,now)
        fresh(stamp,now)
        sensor=np.frombuffer(data,dtype="<f8",offset=32)
        require(np.all((sensor[:31]>=cfg.hard_low)&(sensor[:31]<=cfg.hard_high)) and
                np.all(abs(sensor[31:])<=cfg.speed),"Feedback out of range")
        q=cfg.kin.joints(sensor[:31])
        root=body_rotation(imu)
        require(tilt(root)<=15 and tilt(waist_rotation(root,q))<=15 and
                np.max(abs(q-q0))<=.003,"Supine pose changed")
        if n==1:
            target=q
        else:
            i=n-2
            # XSoma sequence one is the measured, zero-gain startup handshake.
            state=HEADER.pack(magic,v,kind,n-1,stamp,h)+data[32:]
            row[4]=clock()
            actor.sendall(REQUEST.pack(i,rx,state,*imu,*pad.axes,pad.lt,pad.a,pad.connected,pad.stop))
            reply=actor.recv(DRY_PREVIEW.size+1)
            row[13]=clock()
            if trial=="delay" and i==FAULT_TICK:
                require(reply==b"inject","Injection not reached")
                late=actor.recv(96).decode().split()
                require(late[:2]==["late",str(i)] and int(late[2])>=60000000,"Injection failed")
                info["discarded_ms"]=int(late[2])/1e6
                break
            tick,ms,margin,peak,saturations,*payload=DRY_PREVIEW.unpack(reply)
            row[5:13]=payload[:8]
            row[15]=ms
            target=payload[8:]
            require(tick==i and margin>0 and np.isfinite([ms,margin,peak]).all(),"Actor result")
            metrics.append((ms,margin,peak,saturations))
        cfg.check_preview(target, sensor[:31])
        ready=clock()
        row[14]=ready
        row[16]=time.thread_time_ns()-cpu_start
        fresh(min(stamp,rx),ready)
        send(TARGET.pack(b"SPRT",1,2,n,ready,joint_hash,n,*target,*ZERO,
                         *(ZERO if n==1 else kp),*(ZERO if n==1 else kd),*ZERO))
    info.update(frames=len(metrics),policy_ms=stats([m[0] for m in metrics]),
                min_encoded_margin_rad=min(m[1] for m in metrics),
                peak_estimated_nm=max(m[2] for m in metrics),saturations=metrics[-1][3])


def live_source(peer, sock, readings, xbox, rx, imu):
    while True:
        active=select.select([sock,peer],[],[],.04)[0]
        require(active,"IMU or state timeout")
        if sock in active:
            rx,imu=next(readings)
        if peer in active:
            data=peer.recv(529)
            require(len(data)==528,"XSoma closed state channel")
            received=clock()
            yield data,rx,imu,read_neutral(xbox),received


def live(cfg, actor, trial, out, info, q0, xbox, lease):
    path=os.path.relpath(out/"s")
    args=command(cfg,out,path)
    with socket.socket(socket.AF_CAN,socket.SOCK_RAW,socket.CAN_RAW) as sock, Fusion("supine") as fusion:
        readings=imu_stream(sock,fusion,info["imu"])
        rx,imu=next(readings)
        require(tilt(body_rotation(imu))<=15,"Not supine")
        read_neutral(xbox)
        with (out/"can.log").open("x") as log, child(args,stdout=log,stderr=log) as proc:
            end=clock()+3000000000
            while not Path(path).exists():
                require(proc.poll() is None and clock()<end,"XSoma startup failed")
                next(readings)
            info["can"]=rt.can_layout(proc.pid)
            rt.check_lease(lease)
            with socket.socket(socket.AF_UNIX,socket.SOCK_SEQPACKET) as peer:
                peer.settimeout(.1)
                peer.connect(path)
                pid,uid,_=struct.unpack("3i",peer.getsockopt(socket.SOL_SOCKET,socket.SO_PEERCRED,12))
                require((pid,uid)==(proc.pid,os.geteuid()),"Wrong XSoma peer")
                with rt.supervisor_window(info):
                    steps(cfg,actor,live_source(peer,sock,readings,xbox,rx,imu),peer.sendall,trial,info,q0)
                proc.wait(timeout=3)
    info["can_exit"]=proc.returncode


def audit(out, info, trial):
    c=json.loads((out/"can.json").read_text())
    n=400 if trial=="normal" else FAULT_TICK
    info["disabled"]=sum(m["final_disabled"] for m in c["motors"].values())
    info["attempts"]=c["motor_enable_attempts"]
    require(c["mode"]=="native_supermimic_zero_gain_writeback" and info["attempts"]==0 and
            c["automatic_mode_switch_attempts"]==0 and len(c["motors"])==info["disabled"]==31,
            "Disabled verification failed")
    require(c["policy_target_count"]==n+1 and c["coherent_action_groups"]==n==info["frames"] and
            c["policy_state_count"]==n+1+(trial=="delay") and not c["deadline_misses"] and
            c["memory_locked"] and c["tracked_startup"] and c["direct_policy_start"] and
            c["coherent_action_send"] and c["pd_position_saturation"],"XSoma coverage failed")
    if trial=="delay":
        require(info["can_exit"]==2 and not c["passed"] and c["deadline_stage"]=="target_ipc_pending"
                and c["errors"]==["SuperMimic oldest-feedback 20 ms deadline exceeded"],
                "Unexpected delay rejection")
    else:
        require(info["can_exit"]==0 and c["passed"] and not c["errors"],"XSoma transport failed")
    with (out/"can.json.tx.csv").open() as f:
        require(all(row["powered"]=="0" for row in csv.DictReader(f)),"Nonzero powered marker")
    with (out/"action-tx-audit.log").open("x") as log:
        subprocess.run([sys.executable,"-B",AUDIT,out],stdout=log,stderr=log,check=True)
    info["tx"]=json.loads((out/"action-tx-audit.json").read_text())
    groups={}
    with (out/"action-motor-latency.csv").open() as f:
        for row in csv.DictReader(f):
            s=int(row["sequence"])
            groups[s]=max(groups.get(s,0.),float(row["oldest_feedback_to_driver_upper_ms"]))
    require(set(groups)==set(range(2,n+2)) and 0<max(groups.values())<=20,"TX deadline")
    info["feedback_to_last_driver_ms"]=stats(list(groups.values()))


def offline(cfg, actor, trial, folder, info, q0):
    from motion_controller.core import Pad
    rows=np.loadtxt(folder/"state.csv",delimiter=",",skiprows=1)
    h=order_hash(cfg.motors)
    def source():
        start=clock()
        for i,row in enumerate(rows):
            due=start+20000000*i
            time.sleep(max(0,due-clock())/1e9)
            data=HEADER.pack(b"SPRT",1,1,i+1,due,h)+row[3:65].astype("<f8").tobytes()
            yield data,due,row[65:72],Pad(tuple(row[-3:]))
    packets=[]
    steps(cfg,actor,source(),packets.append,trial,info,q0)
    require(len(packets)==(401 if trial=="normal" else 101),"Incomplete replay")
    for n,packet in enumerate(packets,1):
        magic,v,kind,seq,stamp,order,origin,*body=TARGET.unpack(packet)
        require((magic,v,kind,seq,order,origin)==(b"SPRT",1,2,n,order_hash(cfg.joints),n),"Dry IPC header")
        cfg.check_preview(body[:31], rows[n-1,3:34])
        require(not any(body[31:62]+body[124:]) and
                np.array_equal(body[62:93],ZERO if n==1 else cfg.drive["kp"]) and
                np.array_equal(body[93:124],ZERO if n==1 else cfg.drive["kd"]),"Dry IPC gain profile")


def run(cfg, mode, base, dest):
    report=json.loads((base/"report.json").read_text())
    require(report["disabled_observed"]==31 and report["capture_passed"] and
            not report["pose"]["motor_hard_exceptions"],"No disabled baseline")
    q0=np.asarray(report["pose"]["joint_rad"])
    xbox=None
    if mode=="--poll-disabled":
        from xbox import Xbox
        require(report["boot"]==Path("/proc/sys/kernel/random/boot_id").read_text().strip()
                and 0<=time.time()-(base/"report.json").stat().st_mtime<120
                and os.sched_getaffinity(0)=={3} and os.geteuid()!=0 and
                Path("/sys/module/kcan/srcversion").read_text().strip()==KCAN,"Live preflight")
        geo=json.loads((base/"geometry.json").read_text())
        require(geo["passed"]==geo["samples"]==401,"Invalid supine geometry")
        env=dict(os.environ,PYTHONPATH=f"{POCKET}/runtime/src:{POCKET}/runtime/tools")
        subprocess.run([sys.executable,"-B",POCKET/"scripts/check_kcan.py",SETUP,LOCK,"canfd"],check=True,env=env)
        xbox=Xbox("/dev/input/js0")
    dest.mkdir()
    try:
        with LOCK.open("r+") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            pad_info=check_xbox(xbox) if xbox else None
            for trial in ("normal","delay"):
                out=dest/trial
                out.mkdir()
                prepare(cfg,out)
                info=dict(mode=mode,trial=trial,passed=False,imu={},lease={},xbox=pad_info,power_authorized=False)
                print("Starting",out,flush=True)
                try:
                    a,b=socket.socketpair(socket.AF_UNIX,socket.SOCK_SEQPACKET)
                    cmd=["taskset","-c","4",sys.executable,"-B",__file__,"--worker",cfg.release,str(b.fileno()),trial]
                    with a,b,rt.lease(info["lease"]) as lease,child(cmd,pass_fds=(b.fileno(),)) as proc:
                        b.close()
                        a.settimeout(15)
                        require(a.recv(64)==b"ready","Actor startup failed")
                        a.settimeout(.12)
                        if xbox:
                            rt.configure_compute(proc.pid,info)
                            before=can_snapshot()
                            for bus in BUSES:
                                check_link(bus,before)
                            read_neutral(xbox)
                            with rt.bounded_replay():
                                live(cfg,a,trial,out,info,q0,xbox,lease)
                            after=can_snapshot()
                            for bus in BUSES:
                                check_link(bus,after)
                                for direction in ("rx","tx"):
                                    for k in ("errors","dropped"):
                                        require(before[bus]["stats64"][direction][k]==after[bus]["stats64"][direction][k],
                                                f"{bus} {direction} {k} changed")
                        else:
                            info["actor"]=rt.actor_layout(proc.pid,2)
                            offline(cfg,a,trial,base,info,q0)
                        a.close()
                    require(proc.returncode==0,"Actor exit failed")
                    if xbox:
                        audit(out,info,trial)
                    info["passed"]=True
                except Exception as exc:
                    info["error"]=repr(exc)
                    raise
                finally:
                    save_timing(info,out)
                    (out/"report.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")
                    print(json.dumps(info,allow_nan=False),flush=True)
    finally:
        if xbox:
            xbox.close()


if __name__=="__main__":
    mode,release,arg,output=sys.argv[1:]
    if mode=="--worker":
        worker(release,int(arg),output,0.,0.,model_feedback=True,dry_preview=True)
    else:
        require(mode in ("--poll-disabled","--offline"),"Unsupported operation")
        run(Config(release),mode,Path(arg),Path(output))
