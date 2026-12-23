"""Smooth, phase-specific control target offsets for supine A. Values are degrees."""

import numpy as np


# Selected with four development batches of 120 simulated starts. Bound to the update 1000 policy.
UPDATE_1000 = (
    52.69481750459116,
    22.72886069027511,
    4.3337558673003365,
    -14.939232814078029,
    -1.6826550603820862,
    -12.61496644239361,
    -2.8083757420996993,
    -1.7915497567621494,
    -0.16889504909816389,
    24.0,
    -13.0,
)


def adjust(delta, values):
    t = np.arange(len(delta))

    def ramp(a, b):
        u = np.clip((t - a) / (b - a), 0, 1)
        return u * u * (3 - 2 * u)

    def pulse(j, x, a, b, c, d):
        delta[:, j] += np.deg2rad(x) * ramp(a, b) * (1 - ramp(c, d))

    left, roll, pitch, side, reach, clearance, arm, waist, hip, turn, elbow_gap = values
    pulse(20, left, 95, 125, 156, 172)
    pulse(27, roll, 192, 211, 228, 244)
    pulse(26, pitch, 191, 212, 231, 247)
    pulse(22, side, 192, 212, 228, 245)
    pulse(21, reach, 196, 213, 228, 243)
    pulse(22, elbow_gap, 218, 232, 245, 260)
    pulse(22, clearance, 238, 257, 270, 290)
    pulse(21, arm, 239, 256, 268, 284)
    pulse(12, waist, 213, 233, 248, 265)
    pulse(0, hip, 50, 68, 90, 110)
    pulse(13, turn, 50, 65, 83, 104)
