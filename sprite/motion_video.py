"""Render the English, continuous 70 s Motion Controller demo on macOS."""

import argparse
import json
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d
from .rise_video import (
    W,
    H,
    STAGE,
    BG,
    TEXT,
    BLUE,
    MINT,
    GOLD,
    RULE,
    FAINT,
    BRAND,
    DIGITS,
    LABEL,
    SMALL,
    TITLE,
    studio,
    robot,
)


def render(folder, beat):
    with np.load(folder / "bundle/replay.npz") as data:
        z = dict(data)
    q = z["qpos"]
    if len(q) != 3500 or np.flatnonzero(z["mode"] == "DANCE").tolist() != list(range(1650, 2610)):
        raise ValueError("Expected the standard 70 s controller replay")
    transfer = int(np.flatnonzero(z["mode"] == "TRANSFER")[0])
    ready = int(np.flatnonzero(z["mode"] == "VELOCITY")[0])
    manifest = folder / "bundle/manifest.json"

    meta = json.loads(manifest.read_text()) if manifest.exists() else {}
    v2 = meta.get("adjustment") is not None
    controller_title = "Motion Controller v2" if v2 else "Motion Controller"
    if (
        meta.get("training", {}).get("candidate") == "opt09"
        and meta.get("control_profile_sha256")
        == "157750910aa8da7698b1b6818bd51efc48338a8db2302350ddda800cad14d2fa"
    ):
        controller_title = "Motion Controller v2.1"
    elif meta.get("release") == "v2.1.1":
        controller_title = "Motion Controller v2.1.1"
    root = z["root"][700]
    orientation = np.rad2deg(np.arctan2(root[1, 0], root[0, 0])) - 85.3 if v2 else 0.0
    m = studio()
    m.vis.global_.offwidth, m.vis.global_.offheight = W, STAGE
    d = mj.MjData(m)
    cam = mj.MjvCamera()
    centers = []
    for pose in q:
        d.qpos[:] = pose
        mj.mj_kinematics(m, d)
        pts = d.xpos[2:]
        centers.append((pts.min(0) + pts.max(0)) / 2)
    centers = gaussian_filter1d(centers, 12, axis=0)
    centers[:, 2] += 0.015
    stages = [
        (0, "Standing up"),
        (transfer - 150, "Holding balance"),
        (transfer, "Switching to XSoma"),
        (ready, "Waiting for LT"),
        (700, "LT engaged"),
        (715, "Walk"),
        (740, "Moving · A ignored"),
        (900, "Walk"),
        (1000, "LT released · Braking"),
        (1210, "Standing by"),
        (1400, "Short press on A"),
        (1480, "Released too soon"),
        (1550, "Hold A to dance"),
        (1650, "Pocket Funk"),
        (2610, "Returning to XSoma"),
        (2720, "Waiting for LT"),
        (2900, "LT re-engaged"),
        (2915, "Walking again"),
        (3200, "Braking"),
        (3410, "Standing by"),
    ]
    ticks = [0, transfer, 715, 1000, 1550, 1650, 2610, 2915, 3200, 3500]
    phases = ["Rise", "Handoff", "Walk", "Brake", "Hold A", "Dance", "Return", "Walk", "Stand"]

    def frame(i):
        t = i / 50
        mode = z["mode"][i]
        dance = mode == "DANCE"
        color = MINT if dance else GOLD if mode == "TRANSFER" else BLUE
        im = Image.new("RGB", (W, H), BG)
        cam.azimuth = orientation + np.interp(
            t, [0, 6, 18, 30, 35, 44, 52, 59, 70], [155, 187, 210, 255, 267, 284, 261, 222, 193]
        )
        cam.elevation = np.interp(t, [0, 5, 14, 26, 35, 52, 65], [-36, -15, -14, -16, -11, -12, -17])
        cam.distance = np.interp(
            t, [0, 3, 6, 14, 28, 35, 51, 58], [1.38, 1.48, 1.61, 1.71, 1.64, 1.59, 1.62, 1.72]
        )
        cam.lookat[:] = centers[i]
        d.qpos[:] = q[i]
        mj.mj_forward(m, d)
        renderer.update_scene(d, camera=cam)
        renderer.scene.flags[mj.mjtRndFlag.mjRND_FOG] = 1
        im.paste(Image.fromarray(renderer.render()), (0, 92))
        g = ImageDraw.Draw(im)

        def put(x, y, v, f=SMALL, c=TEXT, anchor="lm"):
            g.text((x, y), v, font=f, fill=c, anchor=anchor)

        put(44, 47, "OpenSprite", BRAND, MINT)
        put(285, 47, controller_title, BRAND)
        put(960, 47, [txt for a, txt in stages if i >= a][-1], TITLE, color, "mm")
        put(1872, 47, "MUJOCO   /   VIRTUAL XBOX", DIGITS, FAINT, "rm")
        put(56, 185, "Active policy", SMALL, FAINT)
        put(56, 240, "NablaMimic" if mode == "RISE" else "XMimic" if dance else "XSoma", BRAND, color)
        put(56, 292, "Supine A" if mode == "RISE" else "Pocket Funk" if dance else "Arm Swing", DIGITS)
        put(56, 413, "Simulation time", SMALL, FAINT)
        put(56, 467, f"{t:05.2f} s", BRAND)
        put(56, 598, "Pelvis height", SMALL, FAINT)
        put(56, 645, f"{q[i,2]*100:.1f} cm", BRAND)
        if v2:
            put(56, 777, "Left wrist roll", SMALL, FAINT)
            put(56, 824, f"{np.rad2deg(q[i,27]):+.1f}°", BRAND, MINT)
        put(1470, 185, "Xbox input", LABEL)
        for j, (key, val) in enumerate([("LT", bool(z["armed"][i])), ("A", bool(z["a"][i]))]):
            x = 1512 + j * 121
            g.ellipse((x - 38, 248, x + 38, 324), fill=MINT if val else RULE)
            put(x, 286, key, DIGITS, BG if val else TEXT, "mm")
        if dance:
            put(1470, 420, "Dance frames", SMALL, FAINT)
            put(1470, 483, f"{z['frame'][i]:03d} / 960", BRAND, MINT)
            frac = z["frame"][i] / 960
        else:
            put(1470, 420, "Hold A while stationary", SMALL, FAINT)
            frac = (i - 1550) / 100 if 1550 <= i < 1650 else (i - 1400) / 100 if 1400 <= i < 1480 else 0
            put(1470, 483, f"{frac*2:.2f} / 2.00 s", BRAND, color)
        g.rectangle((1470, 544, 1830, 551), fill=RULE)
        if frac:
            g.rectangle((1470, 544, 1470 + 360 * frac, 551), fill=color)
        put(1470, 644, "Forward command", SMALL, FAINT)
        put(1470, 704, f"{z['cmd'][i,0]:.2f} m/s", BRAND)
        for n, label in enumerate(phases):
            a, b = ticks[n : n + 2]
            x = 45 + n * 205
            put(x, 991, label, SMALL, MINT if i >= b else color if i >= a else FAINT)
            g.rectangle((x, 1030, x + 175, 1036), fill=RULE)
            if i > a:
                g.rectangle(
                    (x, 1030, x + 175 * min(1, (i - a) / (b - a)), 1036), fill=MINT if i >= b else color
                )
        return im

    with mj.Renderer(m, height=STAGE, width=W) as renderer:
        ff = next(
            robot.UPSTREAM.glob(
                ".venv-umr/lib/python*/site-packages/imageio_ffmpeg/binaries/ffmpeg-macos-*"
            )
        )
        sheet = Image.new("RGB", (1280, 1080))
        key = [0, 850, 1630, 1890, 2390, 3120]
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
                "-i",
                str(beat),
                "-filter_complex",
                "[1:a]adelay=33000:all=1,apad=whole_dur=70[a]",
                "-map",
                "0:v",
                "-map",
                "[a]",
                "-c:a",
                "aac",
                "-b:a",
                "160k",
                "-t",
                "70",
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
                str(folder / "opensprite-motion-en.mp4"),
            ],
            stdin=subprocess.PIPE,
        ) as proc:
            for i in range(0, len(q), 2):
                im = frame(i)
                if i in key:
                    k = key.index(i)
                    sheet.paste(im.resize((640, 360)), ((k % 2) * 640, (k // 2) * 360))
                proc.stdin.write(im.tobytes())
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Encoding failed")
            sheet.save(folder / "preview-en.jpg", quality=93)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("runs/controller"))
    parser.add_argument(
        "--beat", type=Path, default=Path("../xmimic-open-sprite/policies/pocket-funk-floor/beat.wav")
    )
    args = parser.parse_args()
    render(args.folder, args.beat)
