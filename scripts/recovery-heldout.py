"""Evaluate a frozen offline package on the held-out trial using the original restart grid."""

import importlib.util
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/recovery"
RISE_ONLY = "--rise-only" in sys.argv
WRIST_PATCH = "--wrist-patch" in sys.argv
SUFFIX = "-wrists" if WRIST_PATCH else ("-rise" if RISE_ONLY else "")
OUT = RUN / ("offline" + SUFFIX)
V2 = ROOT / "runs/v2/unpacked"
sys.path.insert(0, str(RUN))
Models = importlib.import_module(OUT.name + ".motion_controller.core").Models


def main():
    # Reuse the original observation reconstruction. Load v2 for the manifest
    # check in a separate import context, then use only the new package.
    source = ROOT / "scripts/analyze-rise-00PvNakb.py"
    spec = importlib.util.spec_from_file_location("observations", source)
    a = importlib.util.module_from_spec(spec)
    sys.argv = [str(source), str(V2)]
    spec.loader.exec_module(a)
    held = Models(OUT / "bundle")
    a.models = held
    a.BUNDLE = OUT / "bundle"
    a.p = held.p
    a.scene = a.Scene(a.BUNDLE)
    a.m = a.scene.m
    _, pre, post = a.playback()
    clipped = abs(pre[:, 3] - post[:, 3]) > 1e-5
    print("Frozen history clipping", int(clipped[250:281].sum()))
    records = []
    for i in (230, 240, 250, 260, 270):
        for v in (0, 0.5, 1):
            for mu in (0.85, 1.0, 1.15):
                # Use the same logged preceding target for both cold plant resets.
                r, _ = a.trial(("hold", "last", mu, "v2", 0.005, 20, i, v, -1))
                r["gain"] = "10/0.50 v2" if RISE_ONLY else "8/0.35 all wrists"
                records.append(r)
        print(i, sum(r["result"] == "balance" for r in records[-9:]), flush=True)
    (RUN / f"heldout{SUFFIX}.json").write_text(
        json.dumps(
            dict(
                candidate=json.loads((OUT / "bundle/manifest.json").read_text())[
                    "actors"
                ],
                frozen_knee_clipped=int(clipped[250:281].sum()),
                frozen_pre=pre[250:281, 3].tolist(),
                frozen_post=post[250:281, 3].tolist(),
                trials=records,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
