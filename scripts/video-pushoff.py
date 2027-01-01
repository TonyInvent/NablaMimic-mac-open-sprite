"""Render the paired synthetic push-off comparison from the repository root."""

import runpy, json, numpy as np
from pathlib import Path
import mujoco as mj
import subprocess, sys
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path.cwd()))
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

api = runpy.run_path("scripts/rise-pushoff.py")
api["init"]("fresh", 9201)
out = api["OUT"]
poses = []
runs = []
idx = 56
data = [
    json.loads(r)
    for r in (out / "balance-fresh.jsonl").read_text().splitlines()
    if json.loads(r)["index"] == idx
]
for v in [
    np.zeros((3, 6)),
    np.array(json.loads(Path("results/rise-pushoff/angles-deg.json").read_text())),
]:
    q = []
    r = api["trial"]((idx, v, True, "balance"), q)
    assert r == {k: v for k, v in data[len(poses)].items() if k != "name"}
    runs.append(r)
    poses.append(np.array(q))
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
rot = d.xmat[m.body("robot/pelvis_link").id].reshape(3, 3)
cam.azimuth = np.rad2deg(np.arctan2(rot[1, 0], rot[0, 0])) + 194
cam.elevation = -17
cam.distance = 1.36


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
times = [i for t in range(210, 311) for i in (t, t)] + list(range(312, 710, 2))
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
            str(out / "push-off.mp4"),
        ],
        stdin=subprocess.PIPE,
    ) as proc,
):
    for t in times:
        im = Image.new("RGB", (1600, 900), BG)
        g = ImageDraw.Draw(im)

        def label(x, y, s, color=TEXT, f=f2):
            g.text((x, y), s, fill=color, font=f, anchor="lm")

        label(32, 41, "OpenSprite    /    Balance at hand release", TEXT, f1)
        label(1020, 41, "MUJOCO    /    BACKWARD PUSH 056", FAINT)
        for j, (q, r) in enumerate(zip(poses, runs)):
            i = min(t - 210, len(q) - 1)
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
                ["v2.1.1    /    Original", "Adjusted push-off"][j],
                (BLUE, MINT)[j],
                f3,
            )
            state = "Rising"
            if j == 0 and t >= 400:
                state = "Timeout · frozen"
            elif j == 1:
                if t >= r["walk"]:
                    state = "XSoma balance"
                elif t >= r["confirmed"] + 150:
                    state = "Transfer"
                elif t >= r["confirmed"]:
                    state = "Upright confirmed"
            label(x + 490, 108, state, GOLD if j == 0 and t >= 400 else TEXT)
            label(x + 32, 772, f"Time   {(i+210)/50:.2f} s", TEXT, f3)
            label(x + 410, 772, f"Height   {q[i,2]*100:.1f} cm", TEXT, f3)
        g.line((800, 78, 800, 805), fill=RULE, width=2)
        label(
            32,
            846,
            f"{t/50:05.2f} s     " + ("0.25× speed" if 210 <= t <= 310 else "1× speed"),
            FAINT,
        )
        label(
            418,
            846,
            "Backward disturbance at 4.58 s",
            GOLD if 230 <= t <= 300 else FAINT,
        )
        label(1170, 846, "Offline simulation only", FAINT)
        if t == 272:
            im.save(out / "push-off.jpg", quality=93)
        proc.stdin.write(im.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0
