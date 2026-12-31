"""Device-free Xbox session regression with measured rise and release motion feedback."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rise_session as rs
from bridge import require
from foot_clearance_replay import read_trace
from replay import recordings, stats


def check(cfg, trace):
    from motion_controller.scenario import scripted
    from motion_controller.core import Pad

    measured, sent = read_trace(trace, cfg)
    require(len(measured) >= 700, "Need a complete recorded rise")
    z = recordings(cfg)
    info = {}
    guard = rs.MotionGuard(cfg, info)
    order = rs.order_hash(cfg.motors)
    timings, actions, frames = [], [], []
    measured_rise = 0
    target_diff = 0.
    with rs.Native(cfg) as ctrl, rs.XSomaCheck(cfg) as pd:
        session = rs.Rise(cfg, ctrl, pd)
        phase = "STARTUP"
        for i in range(3500):
            # The release's starting pose exceeds the physical shoulder feedback limit.
            # Use an actual rise, then drive the walking and dance inputs with the release replay.
            sensor = measured[i] if i < 700 else z["sensor"][i]
            pad = scripted(i)
            stamp = 1_000_000_000 + i*20_000_000
            guard.observe(sensor[:62], i+1, stamp, phase)
            start = time.monotonic_ns()
            now = rs.clock()
            state = rs.HEADER.pack(b"SPRT",1,1,i+2,now,order)+sensor[:62].astype("<f8").tobytes()
            msg = rs.motion_request(i, now, state, sensor[62:], guard.requests(pad))
            try:
                packet = rs.motion_response(session, i, msg)
            except Exception as e:
                raise RuntimeError(f"Motion tick {i} after {session.events}") from e
            tick, mode, settled, armed, frame, vx, vy, yaw, *target = rs.RESULT.unpack(packet)
            phase = rs.MODES[mode]
            cfg.check_preview(target, sensor[:31])
            guard.finish_frame(i+1, stamp, phase, settled, pad)
            timings.append((time.monotonic_ns()-start)/1e6)
            require(tick == i and np.array_equal(target,session.last),"IPC changed the policy target")
            if i < 700 and phase == "RISE":
                measured_rise += 1
            if i < 700 and (phase == "RISE" or not cfg.changed_walk):
                target_diff = max(target_diff,float(np.max(np.abs(sent[i]-target))))
            if i >= 700:
                require(phase == z["mode"][i] and armed == z["armed"][i] and
                        frame == z["frame"][i] and
                        max(abs(z["cmd"][i]-[vx,vy,yaw])) < 1e-9,
                        f"Xbox reference mismatch at {i}, {session.events}")
                require(np.array_equal(target,session.result.bounded),"Unexpected target modification")
            if phase == "DANCE":
                frames.append(frame)
            actions.append([vx,vy,yaw])
        require(frames == list(range(1,961)) and pd.calls == 3500,"Incomplete session")
        require(measured_rise == session.events[1][0] > 0, "Incomplete rise comparison")
        require(target_diff < 1e-6, f"Recorded rise changed by {target_diff} rad")
        require(not guard.status["balance_only"] and not guard.status["rearm_required"],"Guard restricted")
        moving = np.any(np.asarray(actions) != 0, axis=1)
        require(moving[715:1000].all() and not moving[1400:2900].any() and
                moving[2915:3200].all() and not moving[-1],"Incomplete brake or rearm")
        # Force an actual link loss while turning, then reconnect with stale held LT.
        def step(pad):
            nonlocal i
            i += 1
            sensor = z["sensor"][-1]
            now = rs.clock()
            state = rs.HEADER.pack(b"SPRT",1,1,i+2,now,order)+sensor[:62].astype("<f8").tobytes()
            msg = rs.motion_request(i,now,state,sensor[62:],guard.requests(pad))
            reply = rs.RESULT.unpack(rs.motion_response(session,i,msg))
            return reply[3], np.array(reply[5:8])
        require(step(Pad(lt=True))[0],"LT did not arm")
        armed, cmd = step(Pad((.4,-.4,.7),lt=True))
        require(armed and cmd[0]>0 and cmd[1]<0 and cmd[2]>0,"Xbox axis direction")
        for _ in range(10):
            armed, cmd = step(Pad(connected=False))
            require(not armed,"Loss did not disarm")
        require(not cmd.any() and not step(Pad(lt=True))[0],"Reconnected with stale LT")
        step(Pad())
        require(step(Pad(lt=True))[0],"Fresh rearm failed")
        return dict(passed=True,scope="recorded_rise_then_release_feedback",hardware_io=False,
                    measured_frames=700,release_frames=2800,measured_trace=trace.parents[1].name,
                    events=session.events,walking_or_braking_ticks=int(moving.sum()),
                    dance_frames=len(frames),max_recorded_target_diff_rad=target_diff,
                    measured_rise_frames=measured_rise,post_rise_matches_native=True,link_loss_and_rearm=True,
                    tick_ms=stats(timings),pd_checks=pd.calls)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("release")
    ap.add_argument("trace",type=Path)
    ap.add_argument("out",type=Path)
    args = ap.parse_args()
    result = check(rs.Config(args.release), args.trace)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result,flush=True)
