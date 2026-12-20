"""Render one uncut OpenSprite simulation at native control rate on macOS."""

import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
import mujoco as mj
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d
from .nine_video import studio, robot, font
from .lafan_video import CH, BG, TEXT, FAINT, BLUE, MINT, RULE

W, H, STAGE = 1920, 1080, 860
LABEL, SMALL, TITLE = [ImageFont.truetype(CH, n, index=idx) for n, idx in [(29, 2), (24, 0), (37, 2)]]
DIGITS = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 27)
BRAND = font(35, 0)
GOLD = "#ffc388"


def render(path, preview):
    report = json.loads((path / "trials.json").read_text())
    trial = report["rows"][report["demo"]]
    with np.load(path / "demo.npz") as z:
        q = z["q"]
        up, hold, blend, done = [int(z[k]) for k in ("up", "hold", "blend", "done")]
        speed = (
            (z["vel"] / np.array([robot.motor_of(n)[1] for n in robot.JOINT_NAMES]))
            .reshape(-1, 10, 31)
            .max((1, 2))
        )
        torque = z["tor"].reshape(-1, 10, 31).max((1, 2))
        waist = z["tor"][:, 13].reshape(-1, 10).max(1)
        wrist = None
        if "excess" in z:
            wrist = np.rad2deg(
                z["excess"][:, [19, 20, 26, 27]].reshape(-1, 10, 4).max((1, 2)).clip(min=0)
            )
        depth = z["depth"].reshape(-1, 10).max(1)
    assert trial["success"] and up == trial["up"] and len(q) == 1 + up + hold + blend + done
    np.testing.assert_allclose(q[0], np.load(path / "starts.npy")[report["demo"]])
    m = studio()
    m.vis.global_.offwidth, m.vis.global_.offheight = W, STAGE
    d = mj.MjData(m)
    cam = mj.MjvCamera()
    centers = []
    for pose in q:
        d.qpos[:] = pose
        mj.mj_kinematics(m, d)
        pts = d.xpos[2:]
        centers.append((pts.max(0) + pts.min(0)) / 2)
    centers = gaussian_filter1d(centers, 10, axis=0)
    centers[:, 2] += 0.02
    time = np.arange(len(q)) / 50

    def track(vals):
        return gaussian_filter1d(np.interp(time, [0, 1.8, 4.6, 7, 10, 14, 16.5, 21, 26], vals), 22)

    az = track([151, 144, 125, 109, 95, 63, 74, 99, 112])
    elevation = track([-33, -29, -16, -13, -13, -15, -13, -11, -12])
    dist = track([1.21, 1.32, 1.54, 1.57, 1.58, 1.68, 1.68, 1.61, 1.62])
    phases = ["启动过渡", "自主起身", "站稳保持", "动作衔接", "舞蹈"]
    colors = [BLUE, BLUE, MINT, GOLD, MINT]
    ticks = [0, 50, up, up + hold, up + hold + blend, len(q) - 1]

    def frame(i):
        im = Image.new("RGB", (W, H), BG)
        cam.azimuth, cam.elevation, cam.distance = az[i], elevation[i], dist[i]
        cam.lookat[:] = centers[i]
        d.qpos[:] = q[i]
        mj.mj_forward(m, d)
        renderer.update_scene(d, camera=cam)
        renderer.scene.flags[mj.mjtRndFlag.mjRND_FOG] = 1
        im.paste(Image.fromarray(renderer.render()), (0, 92))
        g = ImageDraw.Draw(im)

        def put(x, y, text, f=SMALL, c=TEXT, anchor="lm"):
            g.text((x, y), text, font=f, fill=c, anchor=anchor)

        phase = int(np.searchsorted(ticks[1:-1], i, side="right"))
        accent = colors[phase]
        put(48, 47, "OpenSprite", BRAND, MINT)
        put(272, 47, "/   NablaMimic", BRAND)
        put(960, 47, "仰卧起身  A     ·     " + phases[phase], TITLE, accent, "mm")
        put(1872, 47, "MUJOCO   /   50 Hz   /   1.0×", DIGITS, FAINT, "rm")
        g.line((0, 91, W, 91), fill=RULE, width=2)
        put(48, 997, f"{i/50:05.2f} s", DIGITS, accent)
        for k, label in enumerate(phases):
            x = 323 + 310 * k
            color = colors[k] if k <= phase else FAINT
            put(x, 995, label, LABEL if k == phase else SMALL, color)
            g.rectangle((x, 1028, x + 280, 1034), fill=RULE)
            w = min(1, max(0, (i - ticks[k]) / (ticks[k + 1] - ticks[k])))
            if w > 0:
                g.rectangle((x, 1028, x + 280 * w, 1034), fill=colors[k])
        put(48, 1034, "连续仿真", SMALL, FAINT)
        vals = [
            ("骨盆高度", f"{100*q[i,2]:.1f} cm"),
            ("速度 / 标称值", f"{speed[i-1] if i else 0:.2f}×"),
            ("关节峰值力矩", f"{torque[i-1] if i else 0:.1f} Nm"),
            ("自碰撞重叠", f"{1000*depth[i-1] if i else 0:.2f} mm"),
        ]
        for k, (label, value) in enumerate(vals):
            y = 188 + 119 * k
            put(64, y, label, SMALL, FAINT)
            put(64, y + 45, value, BRAND, TEXT)
        if wrist is not None:
            # Show substep peaks and a trailing four-second history in both plots.
            for k, (name, series, maximum, unit) in enumerate(
                [
                    ("腰部旋转力矩", waist, 5.0, "N·m"),
                    ("手腕角度越界", wrist, max(2.0, np.ceil(wrist.max())), "°"),
                ]
            ):
                x, y = 1480, 188 + 235 * k
                value = series[i - 1] if i else 0.0
                put(x, y, name, SMALL, FAINT)
                put(x, y + 45, f"{value:.2f} {unit}", BRAND, TEXT)
                put(x + 375, y + 45, f"{maximum:.0f} {unit}", SMALL, FAINT, "rm")
                g.line((x, y + 88, x + 375, y + 88), fill=RULE, width=2)
                g.line((x, y + 170, x + 375, y + 170), fill=RULE, width=2)
                trail = [
                    (x + 375 - (i - 1 - j) * 375 / 200, y + 170 - 82 * min(1.0, series[j] / maximum))
                    for j in range(max(0, i - 200), i)
                ]
                if len(trail) > 1:
                    g.line(trail, fill=BLUE if not k else GOLD, width=3)
                    px, py = trail[-1]
                    g.ellipse((px - 4, py - 4, px + 4, py + 4), fill=TEXT)
            put(1480, 644, "最近 4 秒    /    每 20 ms 峰值", SMALL, FAINT)
        return im

    with mj.Renderer(m, height=STAGE, width=W) as renderer:
        if preview:
            sheet = Image.new("RGB", (1280, 1440))
            for j, i in enumerate([0, 116, 214, 278, 385, 665, 925, 1241]):
                sheet.paste(frame(i).resize((640, 360)), (j % 2 * 640, j // 2 * 360))
            sheet.save(path / "preview.jpg", quality=92)
            return
        exe = next(
            robot.UPSTREAM.glob(
                ".venv-umr/lib/python*/site-packages/imageio_ffmpeg/binaries/ffmpeg-macos-*"
            )
        )
        args = [
            str(exe),
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-s",
            "1920x1080",
            "-pix_fmt",
            "rgb24",
            "-r",
            "50",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-threads",
            "6",
            "-preset",
            "veryfast",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-y",
            str(path / "OpenSprite-A.mp4"),
        ]
        with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
            for i in range(len(q)):
                proc.stdin.write(frame(i).tobytes())
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Encoding failed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", type=Path)
    ap.add_argument("--preview", action="store_true")
    args = ap.parse_args()
    render(args.path, args.preview)
