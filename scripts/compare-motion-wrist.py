"""Render the matched 500 Hz v1 and v2 wrist traces with Matplotlib."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path("runs/v2")
a = np.genfromtxt(root / "roll.csv", names=True, delimiter=",")
b = np.genfromtxt(root / "v2-selected/39126/left_wrist_roll.csv", names=True, delimiter=",")
np.testing.assert_allclose(a["angle_deg"][0], b["angle_deg"][0])
fig, axes = plt.subplots(3, 1, figsize=(10, 6.8), dpi=150, sharex=True)
fig.patch.set_facecolor("#0b1524")
fig.text(
    0.11,
    0.93,
    "OpenSprite   /   Left wrist roll during the rise",
    color="white",
    fontsize=19,
    weight="bold",
)
fig.text(
    0.11,
    0.875,
    "Matched starting pose    •    MuJoCo at 500 Hz    •    3.30 s marked by the dotted line",
    fontsize=11,
    color="#b7c9de",
)
for ax, title, field in zip(
    axes, ["Angle (°)", "Motor (N·m)", "Stop (N·m)"], ["angle_deg", "motor_nm", "limit_nm"]
):
    ax.set_facecolor("#0b1524")
    ax.spines[:].set_visible(False)
    ax.set_xlim(2, 5.6)
    ax.grid(color="#314158", alpha=0.55)
    ax.tick_params(colors="#bccde0")
    ax.axvline(3.30, color="#ffffff", ls=":", lw=1)
    ax.set_ylabel(title, color="white")
    for series, color, label in [(a, "#ffb278", "v1"), (b, "#60eacf", "v2")]:
        ax.plot(series["time_s"], series[field], color=color, label=label, lw=1.6)
axes[0].axhline(a["lower_deg"][0], color="#95c6ff", ls="--", label="Lower limit  −42.97°")
axes[0].set_ylim(-53, 43)
axes[0].legend(ncol=3, loc="upper left", frameon=False, labelcolor="white", fontsize=10)
axes[-1].set_xlabel("Time from start (s)", color="white")
axes[-1].set_ylim(-0.22, 2.75)
fig.subplots_adjust(left=0.11, right=0.965, bottom=0.1, top=0.83, hspace=0.12)
fig.savefig(root / "wrist-comparison.png")
