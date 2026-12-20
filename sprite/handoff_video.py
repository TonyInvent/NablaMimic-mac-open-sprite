"""Render the simulated handoff and late input check at 25 fps on macOS."""

import argparse
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d

from .assets import robot
from .handoff import BLEND
from .handoff_study import TICKS
from .nine_video import studio
from .rise_video import (
    W,
    H,
    STAGE,
    BG,
    TEXT,
    FAINT,
    BLUE,
    MINT,
    GOLD,
    RULE,
    LABEL,
    SMALL,
    TITLE,
    DIGITS,
    BRAND,
)


def render(folder, preview):
    with np.load(folder / "rise.npz") as z:
        rise = z["q"]
        up = int(z["up"])
    base = len(rise) - 1
    with np.load(folder / "long_session.npz") as z, np.load(folder / "remote.npz") as original:
        for k in original.files:
            np.testing.assert_array_equal(original[k], z[k][:TICKS])
        q = np.vstack((rise, z["q"]))
        cmd = z["cmd"]
        vel = z["measured"]
        enabled = z["enabled"]
    assert len(q) == base + 17101
    moving = np.cumsum(vel, axis=0)
    moving[25:] -= moving[:-25].copy()
    moving /= np.minimum(np.arange(1, len(vel) + 1), 25)[:, None]
    m = studio()
    m.vis.global_.offwidth, m.vis.global_.offheight = W, STAGE
    d = mj.MjData(m)
    cam = mj.MjvCamera()
    center = []
    for pose in q:
        d.qpos[:] = pose
        mj.mj_kinematics(m, d)
        pts = d.xpos[2:]
        center.append((pts.min(0) + pts.max(0)) / 2)
    center = gaussian_filter1d(center, 12, axis=0)
    center[:, 2] += 0.02
    stages = [
        (0, "仰卧起身"),
        (up, "站稳保持"),
        (base, "切换至行走策略"),
        (base + BLEND, "零速站立"),
        (base + 150, "等待手柄授权"),
        (base + 200, "手柄接管"),
        (base + 220, "前进"),
        (base + 490, "松开 LT · 减速站稳"),
        (base + 680, "重新授权"),
        (base + 700, "左转"),
        (base + 830, "模拟断连 · 减速站稳"),
        (base + 1000, "重连 · 拒绝旧指令"),
        (base + 1050, "零速等待"),
        (base + 16500, "重新授权"),
        (base + 16540, "再次前进"),
        (base + 16820, "松开 LT · 减速站稳"),
        (base + 17000, "零速站立"),
    ]

    def frame(i):
        t = i / 50
        j = i - base - 1
        which = max(k for k, (tick, _) in enumerate(stages) if tick <= i)
        label = stages[which][1]
        color = BLUE if j < 0 else GOLD if j < BLEND or 830 <= j < 1050 else MINT
        im = Image.new("RGB", (W, H), BG)
        cam.azimuth = np.interp(t, [0, 5, 10, 16, 28, 340, 351], [62, 92, 113, 99, 117, 117, 142])
        cam.elevation = np.interp(t, [0, 5, 14, 26], [-39, -16, -13, -15])
        cam.distance = np.interp(t, [0, 3, 6, 14, 18], [1.4, 1.47, 1.58, 1.63, 1.72])
        cam.lookat[:] = center[i]
        d.qpos[:] = q[i]
        mj.mj_forward(m, d)
        renderer.update_scene(d, camera=cam)
        renderer.scene.flags[mj.mjtRndFlag.mjRND_FOG] = 1
        im.paste(Image.fromarray(renderer.render()), (0, 92))
        g = ImageDraw.Draw(im)

        def put(x, y, v, f=SMALL, c=TEXT, anchor="lm"):
            g.text((x, y), v, font=f, fill=c, anchor=anchor)

        put(48, 47, "OpenSprite", BRAND, MINT)
        put(960, 47, label, TITLE, color, "mm")
        put(1872, 47, "MUJOCO   /   VIRTUAL XBOX", DIGITS, FAINT, "rm")
        put(52, 192, "当前控制策略", SMALL, FAINT)
        put(52, 245, "NablaMimic" if j < 0 else "MacMimic", BRAND, color)
        put(52, 295, "起身   /   1,500" if j < 0 else "速度控制   /   100,000", SMALL)
        put(52, 410, "仿真时间", SMALL, FAINT)
        put(52, 460, f"{t:06.2f} s", BRAND)
        put(52, 570, "骨盆高度", SMALL, FAINT)
        put(52, 620, f"{q[i,2]*100:.1f} cm", BRAND)
        if i >= base + 16500:
            put(52, 776, "已跳过 309 秒零速等待", SMALL, GOLD)
            put(52, 818, "仿真连续运行，未重置", SMALL, FAINT)
        for k, (name, unit) in enumerate([("前进速度", "m/s"), ("转向角速度", "rad/s")]):
            y = 192 + k * 204
            a = [0, 2][k]
            put(1472, y, name, LABEL)
            for sub, v in enumerate(["指令", "实测"]):
                put(1472, y + 56 + 53 * sub, v, SMALL, FAINT)
                val = (cmd if sub == 0 else moving)[j, a] if j >= 0 else None
                put(
                    1870,
                    y + 56 + 53 * sub,
                    ("—" if val is None else f"{val:+.2f}  " + unit),
                    DIGITS,
                    BLUE if not sub else MINT,
                    "rm",
                )
        put(1472, 610, "实测为最近 0.5 秒均值", SMALL, FAINT)
        put(1472, 740, "运动指令权限", SMALL, FAINT)
        put(1472, 788, "已授权" if j >= 0 and enabled[j] else "未授权", LABEL, color)
        segments = [
            ("起身", 0),
            ("站稳", up),
            ("策略交接", base),
            ("前进", base + 220),
            ("刹停", base + 490),
            ("转向", base + 700),
            ("断连", base + 830),
            ("再次接管", base + 16500),
        ]
        for n, (txt, a) in enumerate(segments):
            b = segments[n + 1][1] if n < 7 else len(q) - 1
            x = 40 + n * 232
            col = MINT if i >= b else color if i >= a else FAINT
            put(x, 1000, txt, SMALL, col)
            g.rectangle((x, 1034, x + 208, 1040), fill=RULE)
            f = min(1, max(0, (i - a) / ((base + 1050 if n == 6 else b) - a)))
            if f:
                g.rectangle((x, 1034, x + f * 208, 1040), fill=col)
        return im

    with mj.Renderer(m, height=STAGE, width=W) as renderer:
        if preview:
            sheet = Image.new("RGB", (1280, 1080))
            for k, i in enumerate([0, 195, base + 63, base + 442, base + 920, base + 16786]):
                sheet.paste(frame(i).resize((640, 360)), (640 * (k % 2), 360 * (k // 2)))
            sheet.save(folder / "preview.jpg", quality=93)
        else:
            ff = next(
                robot.UPSTREAM.glob(
                    ".venv-umr/lib/python*/site-packages/imageio_ffmpeg/binaries/ffmpeg-macos-*"
                )
            )
            with subprocess.Popen(
                [
                    str(ff),
                    "-v",
                    "error",
                    "-f",
                    "rawvideo",
                    "-s",
                    "1920x1080",
                    "-r",
                    "25",
                    "-pix_fmt",
                    "rgb24",
                    "-i",
                    "-",
                    "-c:v",
                    "libx264",
                    "-threads",
                    "5",
                    "-crf",
                    "16",
                    "-preset",
                    "veryfast",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    "-y",
                    str(folder / "OpenSprite-Handoff.mp4"),
                ],
                stdin=subprocess.PIPE,
            ) as proc:
                for i in [*range(0, base + 1050, 2), *range(base + 16500, len(q), 2)]:
                    proc.stdin.write(frame(i).tobytes())
                proc.stdin.close()
                if proc.wait():
                    raise RuntimeError("Encoding failed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--preview", action="store_true")
    args = ap.parse_args()
    render(args.folder, args.preview)
