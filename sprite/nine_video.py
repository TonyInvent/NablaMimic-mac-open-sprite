"""Render the nine-motion ONNX replay and synchronized references at 50 Hz."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from .assets import robot, scene

FPS, HOLD, SUMMARY = 50, 75, 250
W, H, PANEL = 1920, 1080, 812
BG, FG, DIM, RULE = "#0d1523", "#f6f9ff", "#a4b5cb", "#303e51"
BLUE, MINT, AMBER = "#8bcaff", "#72f0cf", "#ffb579"
# Each pair uses the same world-space camera, even if the policy drifts.
SHOTS = {
    "v5_straight": ("Straight walk", 138),
    "v5_left": ("Left turn", 30),
    "v5_right": ("Right turn", 198),
    "v5_start": ("Start walking", 114),
    "v5_stop": ("Come to a stop", 125),
    "pm01_clearance_walk": ("Clearance walk", 119),
    "Neutral_ID_001135_001495_stand": ("Neutral stand", 124),
    "standing_groove": ("Standing groove", 170),
    "disco_point": ("Disco point", 180),
}


def read_clips(path):
    spec = json.loads((path/"contract.json").read_text())
    rows = json.loads((path/"replay.json").read_text())
    for name, key in [("actor.onnx", "sha256"), ("reference.npz", "reference_sha256")]:
        if hashlib.sha256((path/name).read_bytes()).hexdigest() != spec["onnx"][key]:
            raise ValueError(f"Unexpected {name}")
    if [r["clip"] for r in rows] != list(SHOTS) or spec["robot"]["asset_revision"] != robot.source.ASSET_REVISION:
        raise ValueError("Expected the nine OpenSprite v5 clips")
    with np.load(path/"reference.npz") as ref, np.load(path/"replay.npz") as trace:
        poses = ref["qpos"]
        for row in rows:
            name = row["clip"]
            start = spec["clips"][name]["start"]
            total, steps = row["total"], row["steps"]
            actual = trace[name]
            target = poses[start:start+steps+1]
            if (total != spec["clips"][name]["steps"] or steps > total or
                    actual.shape != (steps+1, 38) or not np.isfinite(actual).all()):
                raise ValueError(f"Invalid replay for {name}")
            np.testing.assert_allclose(actual[0], target[0], atol=1e-6)
            error = np.linalg.norm(actual[:,:3]-target[:,:3], axis=1)
            np.testing.assert_allclose(error[-1], row["pelvis_final_error_m"], atol=1e-6)
            row.update(target=target, actual=actual, error=error, title=SHOTS[name][0])
    return rows, spec["provenance"]["update"]


def font(size, style=2):
    return ImageFont.truetype("/System/Library/Fonts/Avenir Next.ttc", size, index=style)


LARGE, TITLE, MEDIUM, SMALL = font(61, 0), font(44, 0), font(30), font(24)
DIGITS = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 28)


def status(row):
    return ("Completed", MINT) if row["completed"] else ("Stopped early", AMBER)


def board(rows, update):
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)
    draw.text((128, 66), "NablaMimic    /    OpenSprite v5", font=MEDIUM, fill=BLUE)
    draw.text((1792, 66), f"ONNX    /    Update {update:,}    /    50 Hz", font=MEDIUM, fill=DIM, anchor="ra")
    count = sum(row["completed"] for row in rows)
    draw.text((124, 134), f"One policy completed {count} of {len(rows)} motions", font=LARGE, fill=FG)
    for x, field in [(128,"MOTION"), (1140,"CONTROL STEPS"), (1470,"RESULT")]:
        draw.text((x, 260), field, font=SMALL, fill=DIM, anchor="ra" if x == 1140 else "la")
    for i, row in enumerate(rows):
        y = 310+i*75
        name, color = status(row)
        draw.line((128, y, 1792, y), fill=RULE, width=2)
        draw.text((128, y+38), f"{i+1:02}", font=DIGITS, fill=DIM, anchor="lm")
        draw.text((220, y+38), row["title"], font=MEDIUM, fill=FG, anchor="lm")
        draw.text((1140, y+38), f"{row['steps']} / {row['total']}", font=DIGITS, fill=FG, anchor="rm")
        draw.rectangle((1190,y+34,1410,y+42), fill=RULE)
        draw.rectangle((1190,y+34,1190+220*row["steps"]/row["total"],y+42), fill=color)
        draw.text((1470,y+38), name, font=MEDIUM, fill=color, anchor="lm")
    return img


def track(row):
    a, b = row["actual"][:,:2], row["target"][:,:2]
    center = gaussian_filter1d((a+b)/2, 9, axis=0, mode="nearest")
    # Ease back before the robots separate. Neither panel recenters on its own robot.
    spread = np.maximum(np.linalg.norm(a-center, axis=1), np.linalg.norm(b-center, axis=1))
    distance = 1.80 + 1.95*np.maximum(maximum_filter1d(spread, 29)-.13, 0.)
    return center, gaussian_filter1d(distance, 9, mode="nearest")


def studio():
    m = scene.build_model(visual=True, studio=True)
    m.vis.global_.offwidth, m.vis.global_.offheight = W//2, PANEL
    m.vis.quality.shadowsize = 2048
    m.vis.map.fogstart, m.vis.map.fogend = 1.6, 6.0
    m.vis.rgba.fog[:] = [.052, .084, .14, 1.]
    m.vis.headlight.ambient[:] = .42
    m.vis.headlight.diffuse[:] = .62
    return m


def views(renderer, m, data, row, camera, i):
    img = Image.new("RGB", (W,H), BG)
    for side, key in enumerate(("target","actual")):
        data.qpos[:] = row[key][i]
        mj.mj_forward(m, data)
        renderer.update_scene(data, camera=camera)
        sc = renderer.scene
        sc.flags[mj.mjtRndFlag.mjRND_FOG] = 1
        if side == 0:
            for g in sc.geoms[:sc.ngeom]:
                if g.category == mj.mjtCatBit.mjCAT_DYNAMIC:
                    g.rgba[:3] = .48*g.rgba[:3] + [.045,.28,.51]
        img.paste(Image.fromarray(renderer.render()), (side*W//2, 132))
    return img


def overlay(img, rows, k, i, update):
    row = rows[k]
    draw = ImageDraw.Draw(img)
    done = i == row["steps"]
    label, accent = status(row) if done else ("Tracking", MINT)
    draw.text((56, 26), "NablaMimic    /    OpenSprite v5", font=SMALL, fill=DIM)
    draw.text((56, 62), f"{k+1:02}", font=TITLE, fill=BLUE)
    draw.text((142, 62), row["title"], font=TITLE, fill=FG)
    draw.text((W-56, 28), f"ONE POLICY     /     9 MOTIONS     /     UPDATE  {update:,}",
              font=SMALL, fill=DIM, anchor="ra")
    for j in range(len(rows)):
        x = W-56-(len(rows)-j)*62+8
        hue = status(rows[j])[1] if j < k or (j == k and done) else FG if j == k else RULE
        draw.rectangle((x,88,x+54,95), fill=hue)
    draw.line((56,131,W-56,131), fill=RULE, width=2)
    draw.line((W//2,156,W//2,922), fill=RULE, width=2)
    draw.text((W//4,157), "Reference", font=MEDIUM, fill=BLUE, anchor="ma")
    draw.text((3*W//4,157), "ONNX   /   MuJoCo", font=MEDIUM, fill=MINT, anchor="ma")
    draw.rectangle((56,971,W-56,977), fill=RULE)
    draw.rectangle((56,971,56+(W-112)*i/row["total"],977), fill=accent)
    draw.text((56,1024), label, font=MEDIUM, fill=accent, anchor="lm")
    draw.text((356,1024), f"{i/FPS:05.2f} / {row['total']/FPS:05.2f} s", font=DIGITS, fill=FG, anchor="lm")
    draw.text((820,1024), f"Step  {i:>4} / {row['total']}", font=DIGITS, fill=FG, anchor="lm")
    draw.text((W-268,1024), "Pelvis error", font=MEDIUM, fill=DIM, anchor="rm")
    draw.text((W-56,1024), f"{row['error'][i]*100:5.1f} cm", font=DIGITS, fill=FG, anchor="rm")
    return img


def chapters(rows, path):
    lines = [";FFMETADATA1", "title=NablaMimic | OpenSprite v5 | Nine motions"]
    start = 0
    for row in [*rows, dict(title="Results", steps=SUMMARY-HOLD)]:
        end = start + row["steps"] + HOLD
        lines.extend(["[CHAPTER]", f"TIMEBASE=1/{FPS}", f"START={start}", f"END={end}", "title="+row["title"]])
        print(f"{start/FPS:6.2f} s  {row['title']}", flush=True)
        start = end
    path.write_text("\n".join(lines)+"\n")
    return start


def render(path, preview):
    rows, update = read_clips(path)
    m = studio()
    data, camera = mj.MjData(m), mj.MjvCamera()
    camera.elevation = -9
    final = board(rows, update)
    with mj.Renderer(m, height=PANEL, width=W//2) as renderer:
        def shot(k, row, indices):
            center, distance = track(row)
            camera.azimuth = SHOTS[row["clip"]][1]
            for i in indices:
                camera.lookat[:] = [*center[i], .53]
                camera.distance = distance[i]
                img = views(renderer, m, data, row, camera, i)
                yield overlay(img, rows, k, i, update)

        if preview:
            sheet = Image.new("RGB", (3*640, 4*360), BG)
            for k, row in enumerate(rows):
                indices = [row["steps"]] if k < 5 else [row["steps"]//3]
                img = next(shot(k, row, indices))
                sheet.paste(img.resize((640,360)), (640*(k%3),360*(k//3)))
            sheet.paste(final.resize((640,360)), (0,1080))
            sheet.paste(next(shot(0, rows[0], [45])).resize((640,360)), (640,1080))
            sheet.paste(next(shot(3, rows[3], [186])).resize((640,360)), (1280,1080))
            sheet.save(preview)
            return

        ffmpeg = os.getenv("FFMPEG") or shutil.which("ffmpeg") or next(robot.UPSTREAM.glob(
            ".venv-umr/lib/python*/site-packages/imageio_ffmpeg/binaries/ffmpeg-macos-*"))
        with TemporaryDirectory(dir=path) as tmp:
            meta, movie = Path(tmp)/"chapters.txt", Path(tmp)/"nine-motions.mp4"
            count = chapters(rows, meta)
            cmd = [ffmpeg, "-loglevel", "error", "-f","rawvideo", "-pix_fmt","rgb24", "-s",f"{W}x{H}",
                   "-r",str(FPS), "-i","-", "-f","ffmetadata", "-i",meta, "-map","0:v",
                   "-map_metadata","1", "-map_chapters","1", "-c:v","libx264", "-threads","6",
                   "-preset","veryfast", "-crf","17", "-pix_fmt","yuv420p", "-movflags","+faststart", movie]
            with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
                for k, row in enumerate(rows):
                    for i, img in enumerate(shot(k, row, range(row["steps"]+1))):
                        if k == 5 and i == 139:
                            img.save(Path(tmp)/"nine-preview.png")
                        buf = img.tobytes()
                        proc.stdin.write(buf)
                    for _ in range(HOLD-1):
                        proc.stdin.write(buf)
                    print(row["title"], "rendered", flush=True)
                buf = final.tobytes()
                for _ in range(SUMMARY):
                    proc.stdin.write(buf)
            if proc.returncode:
                raise subprocess.CalledProcessError(proc.returncode, cmd)
            movie.replace(path/movie.name)
            (Path(tmp)/"nine-preview.png").replace(path/"nine-preview.png")
            print(f"{count} frames, {count/FPS:.2f} seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=Path("results/nine"))
    parser.add_argument("--preview", type=Path, help="Only write a contact sheet")
    args = parser.parse_args()
    render(args.path, args.preview)
