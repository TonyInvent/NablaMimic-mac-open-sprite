"""Live disabled rise integration. The worker has neither a bus FD nor a command sink."""
import base64
import csv
import json
import os
import resource
from contextlib import nullcontext
import rise_schedule as rt
from pathlib import Path
import socket
import struct
import subprocess
import sys
import time

import numpy as np

import capture_supine
from bridge import Config, Native, require
from imu import body_rotation, waist_rotation
from qualify_sling import child, clock
from replay import stats
from shadow import Shadow, HEADER, DEADLINE_NS
from xsoma_check import XSomaCheck

REQUEST = struct.Struct("<IQ528s10d4?")
FAULT_TICK = 100


DRY_PREVIEW = struct.Struct("<I3dQ8Q31d")


def worker(release, fd, trial, heel, elbow, model_feedback=False, dry_preview=False):
    cfg = Config(release)
    # Import the release and its inference backend before signalling readiness.
    from motion_controller.core import Pad
    require(Pad().connected, "Unexpected release pad default")
    if model_feedback:
        from feedback_geometry import ModelFeedback
        model = ModelFeedback(cfg)
        model.estimate(np.r_[cfg.kin.motors(np.zeros(31)),np.zeros(34),1.,0.,0.,0.])
    with socket.socket(fileno=fd) as channel, Native(cfg) as ctrl, XSomaCheck(cfg) as check, \
            (rt.bounded_replay() if dry_preview else nullcontext()):
        shadow = Shadow(cfg,ctrl,motor_check=check)
        channel.sendall(b"ready")
        while True:
            packet = channel.recv(REQUEST.size+1)
            if not packet:
                break
            if dry_preview:
                entered=clock()
                cpu_start=time.thread_time_ns()
                usage=resource.getrusage(resource.RUSAGE_THREAD)
            i,stamp,data,*fields = REQUEST.unpack(packet)
            imu = fields[:7]
            q = cfg.kin.joints(np.frombuffer(data,dtype="<f8",offset=32,count=31))
            pad = dict(zip(("lt","a","connected","stop"),fields[10:]))
            pad["axes"] = fields[7:10]
            record = dict(seq=i,estimate_ns=stamp,state_b64=base64.b64encode(data),
                          imu_p0=imu,waist=waist_rotation(body_rotation(imu),q),applied=q,
                          healthy=True,supine=i==0,upright=False,stationary=False,
                          hip_heel=heel,hip_elbow=elbow,pad=pad)
            if model_feedback:
                sensor=np.concatenate((np.frombuffer(data,dtype="<f8",offset=32,count=62),imu))
                estimate=model.estimate(sensor,i==0)
                require(not estimate["upright"] and not estimate["verified_support"],
                        "Unexpected support during a disabled supine trial")
                for field in ("supine","upright","stationary","hip_heel","hip_elbow"):
                    record[field]=estimate[field]
            if i==cfg.rise_ticks:
                for expected in ("Rise timeout","latched"):
                    try:
                        shadow.update(record)
                    except (ValueError,RuntimeError) as exc:
                        require(expected in str(exc),str(exc))
                    else:
                        raise ValueError("Missing rise fault")
                require(check.calls==cfg.rise_ticks,"Unexpected post-fault output")
                channel.sendall(f"timeout {i}".encode())
                return
            prepared=clock() if dry_preview else None
            result = shadow.update(record)
            require(result["mode"]=="RISE" and not result["motor_io"],"Unexpected shadow output")
            pd = result["xsoma_pd"]
            if trial=="delay" and i==FAULT_TICK:
                channel.sendall(b"inject")
                begin = clock()
                time.sleep(.060)
                channel.sendall(f"late {i} {clock()-begin}".encode())
                return
            if dry_preview:
                end_usage=resource.getrusage(resource.RUSAGE_THREAD)
                cpu=time.thread_time_ns()-cpu_start
                channel.sendall(DRY_PREVIEW.pack(i, result["policy_ms"], pd["minimum_hard_margin_rad"],
                                pd["peak_estimated_nm"], pd["saturation_count"], entered,prepared,clock(),cpu,
                                end_usage.ru_minflt-usage.ru_minflt,end_usage.ru_majflt-usage.ru_majflt,
                                end_usage.ru_nvcsw-usage.ru_nvcsw,end_usage.ru_nivcsw-usage.ru_nivcsw,
                                *result["preview_target"]))
                continue
            # The receive-only probe supervisor expects scalar diagnostics.
            channel.sendall(("ok %d %.8f %.10f %.8f %d" % (
                i,result["policy_ms"],pd["minimum_hard_margin_rad"],
                pd["peak_estimated_nm"],pd["saturation_count"])).encode())


class Supervisor:
    def __init__(self, channel, baseline, trial, threads, actor_pid, lease, rise_ticks):
        self.rise_ticks = rise_ticks
        self.frame_count = rise_ticks+1 if trial=="normal" else 401
        self.channel, self.trial = channel, trial
        self.threads, self.actor_pid, self.lease = threads, actor_pid, lease
        self.q0 = np.asarray(baseline["pose"]["joint_rad"])
        self.rows = []
        self.latch = None
        self.report = dict(trial=trial, drive_control=False, measured_contact=False,
                           clearance_source="prior static pose model, checked again after acquisition",
                           deadline_ms=20,passed=False)

    def verify_schedule(self, can_pid):
        rt.check_lease(self.lease)
        self.report["schedule"] = dict(threads=self.threads, actor=rt.actor_layout(self.actor_pid,self.threads),
                                       can=rt.can_layout(can_pid), frequency=rt.locked(),
                                       supervisor=sorted(os.sched_getaffinity(0)))

    def receive(self, deadline):
        left = deadline-clock()
        if left<=0:
            return None
        self.channel.settimeout(left/1e9)
        try:
            data = self.channel.recv(256)
        except socket.timeout:
            return None
        require(data,"Worker closed unexpectedly")
        return data.decode().split()

    def observe(self,i,data,imu_rx,imu,pad,q):
        if self.threads:
            rt.check_lease(self.lease)
        stamp = HEADER.unpack_from(data)[4]
        oldest = min(stamp,imu_rx)
        deadline = oldest+DEADLINE_NS
        # Static model clearances are applicable only at the original pose.
        drift = float(abs(q-self.q0).max())
        require(drift<=.003, "Static reference changed, recheck geometry")
        if self.latch:
            self.rows.append([i,"blocked",drift,None,None,None,None,None])
            return
        self.channel.settimeout(.001)
        self.channel.sendall(REQUEST.pack(i,imu_rx,data,*imu,*pad.axes,pad.lt,pad.a,pad.connected,pad.stop))
        answer = self.receive(deadline)
        end = clock()
        require(answer and end<=deadline,f"Unexpected deadline or missing result at tick {i}")
        if i==self.rise_ticks:
            require(answer==["timeout",str(i)],"Unexpected rise timeout response")
            self.latch = "rise_timeout"
            self.rows.append([i,self.latch,drift,(end-oldest)/1e6,None,None,None,None])
        elif self.trial=="delay" and i==FAULT_TICK:
            require(answer==["inject"],"Unconfirmed fault")
            require(self.receive(deadline) is None and clock()>=deadline,"Premature response")
            self.latch = "deadline"
            age = (clock()-oldest)/1e6
            self.report["watchdog_age_ms"] = age
            self.rows.append([i,self.latch,drift,age,None,None,None,None])
        else:
            require(len(answer)==6 and answer[:2]==["ok",str(i)],"Unexpected worker reply")
            metrics = list(map(float,answer[2:]))
            require(np.isfinite(metrics).all() and metrics[1]>0,"Invalid PD check")
            self.rows.append([i,"ok",drift,(end-oldest)/1e6,*metrics])

    def finish(self):
        if self.trial=="delay":
            require(self.latch=="deadline" and len(self.rows)==self.frame_count,"Incomplete fault trial")
            late = self.receive(clock()+100_000_000)
            require(late and late[:2]==["late",str(FAULT_TICK)] and int(late[2])>=60_000_000,
                    "Missing delayed response")
            self.report["late_discarded_ms"] = int(late[2])/1e6
            require(all(r[1]=="blocked" for r in self.rows[FAULT_TICK+1:]),"Unlatched deadline")
        else:
            require(self.latch=="rise_timeout" and len(self.rows)==self.frame_count,"Incomplete static trial")
        self.report["passed"] = True

    def save(self,out):
        with (out/"live.csv").open("x") as f:
            w=csv.writer(f)
            w.writerow("seq result pose_drift_rad oldest_to_check_ms policy_ms margin_rad peak_nm cumulative_saturations".split())
            w.writerows(self.rows)
        ok=[r for r in self.rows if r[1]=="ok"]
        self.report.update(latch=self.latch,accepted=len(ok),
                           blocked=sum(r[1]=="blocked" for r in self.rows))
        if ok:
            self.report.update(policy_ms=stats([r[4] for r in ok]),end_to_end_ms=stats([r[3] for r in ok]),
                               minimum_encoded_margin_rad=min(r[5] for r in ok),
                               peak_estimated_nm=max(r[6] for r in ok),saturations=int(ok[-1][7]))
        return self.report


def main():
    if sys.argv[1]=="--worker":
        worker(sys.argv[2],int(sys.argv[3]),sys.argv[4],*map(float,sys.argv[5:7]),
               model_feedback=sys.argv[7:]==["--model-feedback"])
        return
    release,baseline_path,trial,flag,*extra = sys.argv[1:]
    model_feedback=extra[-1:]==["--model-feedback"]
    if model_feedback:
        extra.pop()
    require(extra in ([],["--rt-threads","1"],["--rt-threads","2"]), "Invalid scheduling option")
    threads = int(extra[1]) if extra else 0
    if threads:
        require(os.sched_getaffinity(0)=={3}, "Start supervisor on CPU 3")
        subprocess.run(["taskset","-c","2","chrt","--fifo","50","true"],check=True)
    require(flag=="--poll-disabled" and trial in ("normal","delay"),"Expected disabled trial")
    base = Path(baseline_path)
    baseline=json.loads((base/"report.json").read_text())
    require(baseline["boot"]==Path("/proc/sys/kernel/random/boot_id").read_text().strip()
            and baseline["capture_passed"] and baseline["disabled_observed"]==31,"Invalid baseline")
    geo=json.loads((base/"geometry.json").read_text())
    require(geo["source"]=="captured_pose_model_estimate" and geo["samples"]==geo["passed"]==401,
            "Incomplete modeled pose")
    gaps=np.loadtxt(base/"model_gaps.csv",delimiter=",")
    require(gaps.shape==(401,2) and np.allclose(gaps,[.1,.022],atol=1e-9,rtol=0),
            "Need fresh dynamic clearance estimation")
    ticks=Config(release).rise_ticks
    sys.argv=[sys.argv[0],release,flag]
    a,b=socket.socketpair(socket.AF_UNIX,socket.SOCK_SEQPACKET)
    cmd=["taskset","-c","4" if threads else "5",sys.executable,"-B",__file__,"--worker",release,str(b.fileno()),trial,
         str(gaps[0,0]),str(gaps[0,1])]
    if model_feedback:
        cmd.append("--model-feedback")
    evidence = {}
    try:
        with a,b,rt.lease(evidence) if threads else nullcontext() as lease:
            env=dict(os.environ,NABLA_RISE_THREADS=str(threads or 1))
            with child(cmd,pass_fds=(b.fileno(),),stdin=subprocess.DEVNULL,env=env) as proc:
                b.close()
                a.settimeout(15)
                require(a.recv(64)==b"ready","Worker start failed")
                if threads:
                    rt.actor_layout(proc.pid,threads)
                observer=Supervisor(a,baseline,trial,threads,proc.pid,lease,ticks)
                if model_feedback:
                    observer.report["clearance_source"]="per-frame IMU and joint kinematics with inferred floor"
                capture_supine.main(observer)
                a.close()
            require(proc.returncode==0,"Worker failed")
    finally:
        if threads:
            print("CPU_LEASE",json.dumps(evidence),flush=True)


if __name__=="__main__":
    main()
