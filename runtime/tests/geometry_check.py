"""Compare kinematic feedback to the recorded MuJoCo state and native handoff."""
import sys
import json
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bridge import Config, Native, MODES, sample, require
from feedback_geometry import ModelFeedback
from replay import recordings


def evaluate(cfg):
    from motion_controller.scenario import scripted
    data=recordings(cfg)
    model=ModelFeedback(cfg)
    keys=["supine","upright","stationary","hip_heel","hip_elbow"]
    estimates=[]
    events=[]
    with Native(cfg) as ctrl:
        for i,row in enumerate(data["sensor"]):
            est=model.estimate(row,i==0)
            require(not est["verified_support"],"Model cannot attest ground support")
            flags=[est[key] for key in keys]
            estimates.append(flags)
            out=ctrl.step(sample(row,data["waist"][i],data["applied"][i],flags,scripted(i),i,i/50))
            mode=MODES[int(out.mode)]
            if not events or mode!=events[-1][1]:
                events.append([i,mode])
            require(mode==data["mode"][i],f"Mode mismatch at {i}")
    y=np.array(estimates)
    labels=data["flags"]
    diff=np.abs(y-labels)>1e-6
    require(not diff[:,[0,1,3,4]].any(),"Pose or clearance disagreement")
    return dict(scope="model_estimate_only",motor_io=False,events=events,frames=len(y),
                stationary_disagreements=np.flatnonzero(diff[:,2]).tolist(),
                false_stationary=np.flatnonzero(diff[:,2] & (y[:,2]>0)).tolist(),
                max_gap_error_m=np.max(abs(y[:,3:]-labels[:,3:])),physical_support_verified=False)


if __name__=="__main__":
    result=evaluate(Config(sys.argv[1]))
    print(result)
    Path(sys.argv[2]).write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
