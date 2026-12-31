"""Compare the integrated C++ actor with the 1,700-frame MacMimic export."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bridge import Config, require


def replay(release, fixture, binary):
    cfg = Config(release)
    require(cfg.toe_v1 and cfg.kin.geometry, "Expected the nonlinear Toe Clearance V1 package")
    require(hashlib.sha256(fixture.read_bytes()).hexdigest() ==
            "9f86ba73411bf1ca84b1a27be2651467d3f136f370da93aaaea620630faa417e",
            "Unexpected Toe Clearance V1 replay")
    with np.load(fixture, allow_pickle=False) as data:
        inputs, reference = data["inputs"], data["raw_actions"]
    require(inputs.shape == (1700, 71) and reference.shape == (1700, 31), "Invalid replay layout")
    stream = cfg.p["q0"].astype("<f8").tobytes() + inputs.astype("<f8").tobytes()
    output = subprocess.run([binary, cfg.bundle], input=stream, stdout=subprocess.PIPE, check=True)
    actual = np.frombuffer(output.stdout, dtype="<f8").reshape(reference.shape)
    np.testing.assert_allclose(actual, reference, rtol=2e-4, atol=2e-4, equal_nan=False)
    return dict(passed=True, hardware_io=False, frames=len(actual), previous_raw_verified=True,
                max_abs_raw_error=float(np.max(np.abs(actual-reference))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("release", "fixture", "binary"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.release, args.fixture, args.binary)))
