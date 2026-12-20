"""Automated virtual Xbox sequence, independent of the simulator."""

from .core import Pad


def scripted(t):
    # Walk, reject a moving A press, brake, reject a short press, then dance.
    if 700 <= t < 1000:
        return Pad((0.55 if t >= 715 else 0, 0, 0), True, 740 <= t < 900)
    if 1400 <= t < 1480 or 1550 <= t < 2800:
        return Pad(a=True)
    if 2900 <= t < 3200:
        return Pad((0.55 if t >= 2915 else 0, 0, 0), True)
    return Pad()


def endurance(t):
    if t < 3500:
        return scripted(t)
    if t < 16500:
        return Pad(connected=False)
    if t < 16700:
        return Pad(a=True, lt=True)
    if 16800 <= t < 18100:
        return Pad(a=True)
    if 18300 <= t < 18600:
        return Pad((0.55 if t >= 18315 else 0, 0, 0), True)
    return Pad()
