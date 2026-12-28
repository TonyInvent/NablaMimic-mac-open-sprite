"""Replay a saved disabled capture through the Jetson IPC worker without CAN."""
import json
import os
from pathlib import Path
import socket
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bridge import Config, HERE, require
from qualify_rise import Supervisor, child, clock
from shadow import HEADER, order_hash
import rise_schedule as rt


def replay(cfg, source, base, threads, trial, output, previous):
    from motion_controller.core import Pad
    evidence = {}
    rows = np.loadtxt(source/"state.csv", delimiter=",", skiprows=1)
    baseline = json.loads((base/"report.json").read_text())
    require(baseline["disabled_observed"] == 31 and baseline["capture_passed"]
            and baseline == json.loads((source/"report.json").read_text()), "Capture mismatch")
    gaps = np.loadtxt(base/"model_gaps.csv", delimiter=",")
    require(rows.shape == (401,75) and gaps.shape == (401,2)
            and np.allclose(gaps, [.1,.022], atol=1e-9, rtol=0), "Unknown static input")
    order = order_hash(cfg.motors)
    a,b = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    cmd = ["taskset","-c","4",sys.executable,"-B",HERE/"qualify_rise.py","--worker",
           cfg.release,str(b.fileno()),trial,*map(str,gaps[0]),*sys.argv[4:]]
    output.mkdir()
    with a,b,rt.lease(evidence) as lease:
        with child(cmd, pass_fds=(b.fileno(),), env=dict(os.environ,NABLA_RISE_THREADS=str(threads))) as proc:
            b.close()
            a.settimeout(15)
            require(a.recv(64) == b"ready", "Worker start failed")
            layout = rt.actor_layout(proc.pid,threads)
            supervisor = Supervisor(a,baseline,trial,threads,proc.pid,lease)
            start = clock()
            for i,row in enumerate(rows):
                due = start+i*20_000_000
                time.sleep(max(0,due-clock())/1e9)
                if set(HERE.glob("build/rt-batch-*")) - previous:
                    a.close()
                    raise RuntimeError("Yielding to hardware trials")
                # Preserve both input ages at the recorded receipt time.
                stamp,imu = (due+int(t-row[2]) for t in row[:2])
                data = HEADER.pack(b"SPRT",1,1,i+1,stamp,order)+row[3:65].astype("<f8").tobytes()
                q = cfg.kin.joints(row[3:34])
                supervisor.observe(i,data,imu,row[65:72],Pad(tuple(row[-3:])),q)
            supervisor.finish()
            report = supervisor.save(output)
            a.close()
        require(proc.returncode == 0, "Worker failed")
    if "--model-feedback" in sys.argv[4:]:
        report["clearance_source"]="per-frame kinematics on saved feedback"
    report.update(source="offline_retimed_static_capture",actor=layout,frequency=evidence)
    (output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(threads,trial,report["latch"],report["blocked"],report["end_to_end_ms"],
          report.get("late_discarded_ms"),evidence["release"]["status"],flush=True)


if __name__ == "__main__":
    cfg = Config(sys.argv[1])
    require(sys.argv[4:] in ([],["--model-feedback"]), "Unknown options")
    source,base,dest = map(Path,sys.argv[2:4])
    previous = set(HERE.glob("build/rt-batch-*"))
    dest.mkdir(exist_ok=True)
    for trial in ("normal","delay"):
        for threads in (1,2):
            if set(HERE.glob("build/rt-batch-*")) - previous:
                break
            replay(cfg,source,base,threads,trial,dest/f"{trial}-{threads}",previous)
