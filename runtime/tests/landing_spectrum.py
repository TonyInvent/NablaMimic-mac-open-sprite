"""Compare Landing Phase observation histories and raw actions in an offline replay."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort


def spectrum(x):
    """Hann-window sinusoidal peak amplitudes at the 50 Hz supervisor rate."""
    w = np.hanning(len(x))
    return abs(np.fft.rfft((x-x.mean(axis=0))*w[:, None], axis=0))*2/w.sum()


def analyze(bundle, replay, previous=None):
    with np.load(replay, allow_pickle=False) as d:
        obs = d["obs"].astype("f")
        raw = d["raw"]
        ticks = d["feedback_ns"]
        target = d["targets"]
    if len(obs) != 211 or np.any(obs[:, 990:]) or np.any(np.diff(ticks) <= 0):
        raise ValueError("Expected 211 consecutive zero-command handoff inputs")
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    model = ort.InferenceSession(str(bundle/"velocity.onnx"), opt, providers=["CPUExecutionProvider"])
    # Replay previous actions recursively. Vary observations only inside this
    # device-free test to measure sensitivity, never in the deployed actor.
    def predict(x, actor=model):
        hist = np.zeros(310, dtype="f")
        outputs = []
        for row in x.copy():
            row[620:930] = hist
            y = actor.run(None, {"obs":row[None, :]})[0][0]
            hist[:-31] = hist[31:]
            hist[-31:] = y
            outputs.append(y)
        return np.stack(outputs)

    error = float(abs(predict(obs)-raw).max())
    if error > 1e-5:
        raise ValueError(f"Actor mismatch {error}")
    # Exclude the ten blend ticks. The stopping sample has no recorded target.
    window = slice(10, 210)
    hz = np.fft.rfftfreq(200, .02)
    k = int(np.flatnonzero(hz == 3.75)[0])
    def leg_rms(y):
        return float(np.sqrt(np.mean(spectrum(y[window, :12])[k]**2)))
    def summarize(y):
        a = spectrum(y[window, :12])
        return dict(dominant_hz=hz[1+np.argmax(a[1:], axis=0)].tolist(),
                    component_deg=a[k].tolist(), rms_component_deg=leg_rms(y))
    joint = np.degrees(obs[:, 279:310].astype(float))
    cmd = np.degrees(raw*.25)
    results = dict(raw_error=error, mean_feedback_hz=210e9/float(ticks[-1]-ticks[0]),
                   interval_ms=np.percentile(np.diff(ticks)/1e6,[0,50,100]).tolist(),
                   bin_hz=.25, raw_scaled=summarize(cmd), sent=summarize(np.degrees(target)),
                   measured=summarize(joint), sensitivity={})
    if previous:
        baseline = ort.InferenceSession(str(previous/"velocity.onnx"), opt,
                                        providers=["CPUExecutionProvider"])
        prior = np.degrees(predict(obs, baseline).astype(float)*.25)
        results["previous_xsoma_same_feedback"] = summarize(prior)
    # Exclude command and previous-action slots. Term-major 10-frame history.
    idx = np.arange(620).reshape(2,10,31)
    groups = dict(all_sensors=np.r_[0:620,930:990], position=np.arange(310),
                  velocity=np.arange(310,620), gyro=np.arange(930,960),
                  gravity=np.arange(960,990), legs=idx[:,:,:12].ravel(),
                  ankles=idx[:,:,[4,5,10,11]].ravel(), upper_body=idx[:,:,12:].ravel(),
                  leg_rates=idx[1,:,:12].ravel(), upper_rates=idx[1,:,12:].ravel(),
                  ankle_rates=idx[1,:,[4,5,10,11]].ravel(),
                  knee_rates=idx[1,:,[3,9]].ravel(), hip_rates=idx[1,:,[0,1,2,6,7,8]].ravel())
    for name, cols in groups.items():
        modified = obs.copy()
        # Use a constant pose and zero rates for the selected channels.
        fixed = np.zeros(993, dtype="f")
        fixed[:310] = np.tile(obs[window,279:310].mean(0),10)
        g = obs[window,987:990].mean(0)
        fixed[960:990] = np.tile(g/np.linalg.norm(g),10)
        modified[:,cols] = fixed[cols]
        y = np.degrees(predict(modified).astype(float)*.25)
        results["sensitivity"][name] = dict(component_deg=leg_rms(y),
            relative_to_recorded=leg_rms(y)/leg_rms(cmd),
            last_second_max_leg_range_deg=float(np.ptp(y[-50:,:12],axis=0).max()))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle",type=Path)
    parser.add_argument("replay",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--previous",type=Path)
    args = parser.parse_args()
    result = analyze(args.bundle, args.replay, args.previous)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(result)
