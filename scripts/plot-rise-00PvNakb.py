"""Plot the held-out trajectory, the six stored replays and reconstructed action path."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

folder = Path(__file__).resolve().parents[1] / "results/controller-v2/analysis-00PvNakb"
a = np.genfromtxt(folder / "aligned.csv", delimiter=",", names=True)
t = a["s"]
ink = "#172b40"
rust = "#b43c20"
blue = "#136a91"
teal = "#04755b"
gray = "#516171"
plt.rcParams.update(
    {
        "font.size": 10.5,
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": gray,
        "ytick.color": gray,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#b5c4cf",
        "legend.frameon": False,
    }
)
fig, axs = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
fig.subplots_adjust(top=0.864, bottom=0.112, left=0.107, right=0.97, hspace=0.44)
fig.text(
    0.057,
    0.951,
    "OpenSprite v2    /    The missed rise",
    fontsize=22,
    fontweight="bold",
)
fig.text(
    0.057,
    0.914,
    "00PvNakb    •    50 Hz    •    Amber marks 5.0–5.6 s. The hardware trace ends at 8.0 s.",
    color=gray,
    fontsize=12,
)
for ax in axs:
    ax.axvspan(5, 5.6, color="#fef2dd", zorder=-4)
    ax.grid(axis="y", color="#e4e9ec")
    ax.set_xlim(4.5, 8.02)
    ax.tick_params(length=0, pad=6)
    ax.xaxis.set_major_locator(MultipleLocator(0.25))
    ax.set_axisbelow(True)
for ax, key, label, gate in [
    (axs[0], "height", "Height (m)", 0.38),
    (axs[1], "Rzz", "Root Rzz", 0.9),
    (axs[2], "knee", "Left knee (rad)", None),
]:
    ax.fill_between(t, a[key + "_min"], a[key + "_max"], color="#9acfe3", alpha=0.9)
    ax.plot(
        t, a[key + "_median"], color=blue, lw=1.5, label="Six replays, median and range"
    )
    ax.plot(t, a[key], color=rust, lw=2, label="Robot")
    if gate:
        ax.axhline(gate, color=gray, dashes=(3, 3), lw=1)
        ax.axvspan(7.26, 7.92, color="#d8f2eb", zorder=-4)
    ax.set_ylabel(label)
axs[0].legend(loc="lower right", ncol=2, fontsize=10)
axs[0].set_title(
    "Inferred height falls as the pelvis tilts toward upright",
    loc="left",
    weight="bold",
    fontsize=12,
)
axs[1].set_title(
    "Green marks the only upright streak, 33 of 50 required samples",
    loc="left",
    weight="bold",
    fontsize=12,
)
axs[2].set_title(
    "The left knee flexes again as all six simulations extend",
    loc="left",
    weight="bold",
    fontsize=12,
)
ax = axs[3]
ax.set_title(
    "Left knee on recorded inputs, before and after the position envelope",
    loc="left",
    weight="bold",
    fontsize=12,
)
for k, color, label, lw in [
    ("knee_pre", "#7448a0", "Before envelope", 1.4),
    ("knee_logged", teal, "Logged request", 2),
    ("knee", rust, "Measured", 1.75),
]:
    ax.plot(t, a[k], color=color, lw=lw, label=label)
ax.legend(loc="upper right", ncol=3, fontsize=9, bbox_to_anchor=(1.01, 1.04))
ax.set_ylabel("Angle (rad)")
ax.set_xlabel("Time from policy start (s)")
fig.text(
    0.058,
    0.026,
    "Height uses modeled ground alignment. Feedback precedes the request on each tick. The pre-envelope trace uses local ONNX playback.",
    fontsize=9.5,
    color=gray,
)
fig.savefig(folder / "rise.png", dpi=165)
