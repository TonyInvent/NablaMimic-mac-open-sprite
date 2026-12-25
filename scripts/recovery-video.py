"""Render a silent paired synthetic disturbance test from the frozen test set."""

import json
from pathlib import Path
import subprocess
import runpy
import sys

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from sprite.rise_video import (
    studio,
    robot,
    font,
    BG,
    MINT,
    BLUE,
    TEXT,
    GOLD,
    FAINT,
    RULE,
)

out = root / "runs/recovery"
api = runpy.run_path(str(root / "scripts/recovery-fit.py"))
api["init"]("test")
idx = 38
poses = []
runs = []
for tag, profile, comp, file, row in [
    ("base", "v2", False, "original-test", idx),
    ("opt09", "v2", False, "rise-only", idx),
]:
    q = []
    r = api["rollout"]((idx, tag, profile, True, False, comp), q)
    assert r == json.loads((out / (file + ".jsonl")).read_text().splitlines()[row])
    poses.append(np.array(q))
    runs.append(r)
assert runs[0]["status"] == "Rise timeout" and runs[1]["status"] == "balance"
print(runs, flush=True)
m = studio()
w, h = 800, 590
m.vis.global_.offwidth = w
m.vis.global_.offheight = h
d = mj.MjData(m)
cam = mj.MjvCamera()
heading = poses[1][-1]
d.qpos[:] = heading
mj.mj_forward(m, d)
rot = d.xmat[1].reshape(3, 3)
cam.azimuth = np.rad2deg(np.arctan2(rot[1, 0], rot[0, 0])) + 120
cam.elevation = -17
cam.distance = 1.56


def centers(q):
    pts = []
    for pose in q:
        d.qpos[:] = pose
        mj.mj_kinematics(m, d)
        pts.append((d.xpos[1:].min(0) + d.xpos[1:].max(0)) / 2)
    return gaussian_filter1d(pts, 9, axis=0)


centers = list(map(centers, poses))
ff = next(
    robot.UPSTREAM.glob(
        ".venv-umr/lib/python*/site-packages/imageio_ffmpeg/binaries/ffmpeg-macos-*"
    )
)
f1 = font(36, 0)
f2 = font(24, 2)
f3 = font(28, 0)
times = [*range(0, 210, 2), *range(210, 311), *range(312, 710, 2)]
with (
    mj.Renderer(m, height=h, width=w) as renderer,
    subprocess.Popen(
        [
            str(ff),
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-s",
            "1600x900",
            "-r",
            "25",
            "-pix_fmt",
            "rgb24",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out / "v21-comparison.mp4"),
        ],
        stdin=subprocess.PIPE,
    ) as proc,
):
    for t in times:
        im = Image.new("RGB", (1600, 900), BG)
        g = ImageDraw.Draw(im)

        def label(x, y, s, color=TEXT, f=f2):
            g.text((x, y), s, fill=color, font=f, anchor="lm")

        label(32, 41, "OpenSprite    /    Recovery after a perturbation", TEXT, f1)
        label(1020, 41, "MUJOCO    /    SYNTHETIC TEST 038", FAINT)
        for j, (q, r) in enumerate(zip(poses, runs)):
            i = min(t, len(q) - 1)
            d.qpos[:] = q[i]
            mj.mj_forward(m, d)
            cam.lookat[:] = centers[j][i]
            renderer.update_scene(d, camera=cam)
            renderer.scene.flags[mj.mjtRndFlag.mjRND_FOG] = 1
            x = j * w
            im.paste(Image.fromarray(renderer.render()), (x, 144))
            label(
                x + 32,
                108,
                ["v2    /    Original", "v2.1    /    Recovery 09"][j],
                (BLUE, MINT)[j],
                f3,
            )
            state = "Rising"
            if j == 0 and t >= 400:
                state = "Timeout · frozen"
            elif j == 1:
                if t >= r["walk"]:
                    state = "XSoma balance"
                elif t >= r["transfer"]:
                    state = "Transfer"
                elif t >= r["confirmed"]:
                    state = "Upright confirmed"
            label(x + 490, 108, state, GOLD if j == 0 and t >= 400 else TEXT)
            label(x + 32, 772, f"Pelvis   {q[i,2]*100:.1f} cm", TEXT, f3)
            label(x + 410, 772, f"Left knee   {q[i,10]:.2f} rad", TEXT, f3)
        g.line((800, 78, 800, 805), fill=RULE, width=2)
        label(
            32,
            846,
            f"{t/50:05.2f} s     " + ("0.5× speed" if 210 <= t <= 310 else "1× speed"),
            FAINT,
        )
        label(
            418,
            846,
            "Same start and impulse at 4.76 s",
            GOLD if 230 <= t <= 300 else FAINT,
        )
        label(1170, 846, "Offline simulation only", FAINT)
        if t == 272:
            im.save(out / "v21-preview.jpg", quality=93)
        proc.stdin.write(im.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0
