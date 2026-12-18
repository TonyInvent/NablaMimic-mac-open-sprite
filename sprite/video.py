"""Render the Pocket Funk reference beside the recorded ONNX simulation."""
import argparse
import os
import subprocess
import shutil
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .assets import scene, XMIMIC, robot

WIDTH, HEIGHT = 1280, 800
TICKS = 960


def frames(path):
    actual = np.load(path/"replay.npz")["pocket_funk"]
    ref = np.load(path/"reference.npz")["qpos"]
    assert len(actual) == len(ref) >= TICKS
    m = scene.build_model(visual=True, studio=True)
    m.vis.global_.offwidth, m.vis.global_.offheight = WIDTH, HEIGHT
    m.vis.quality.shadowsize = 2048
    m.vis.map.fogstart, m.vis.map.fogend = 1.4, 5
    m.vis.rgba.fog[:] = [.052,.084,.14,1]
    m.vis.headlight.ambient[:] = .43
    m.vis.headlight.diffuse[:] = .6
    d, target = mj.MjData(m), mj.MjData(m)
    opt, cam = mj.MjvOption(), mj.MjvCamera()
    cam.azimuth, cam.distance, cam.elevation = 180, 1.96, -6
    cam.lookat[:] = [.035,0,.54]
    face = "/System/Library/Fonts/Avenir Next.ttc"
    title = ImageFont.truetype(face, 35, index=0)
    label = ImageFont.truetype(face, 23, index=2)
    small = ImageFont.truetype(face, 19, index=2)
    mint, blue = "#73f6d1", "#8ecdff"
    with mj.Renderer(m, height=HEIGHT, width=WIDTH) as renderer:
        for i in range(TICKS):
            for data, pose, offset in ((d,actual[i],.58), (target,ref[i],-.58)):
                data.qpos[:] = pose
                data.qpos[1] += offset
                mj.mj_forward(m, data)
            renderer.update_scene(d, camera=cam)
            sc = renderer.scene
            first = sc.ngeom
            mj.mjv_addGeoms(m, target, opt, mj.MjvPerturb(), mj.mjtCatBit.mjCAT_DYNAMIC, sc)
            for j in range(first, sc.ngeom):
                g = sc.geoms[j]
                g.rgba[:3] = .48*g.rgba[:3] + [.045,.28,.51]
            sc.flags[mj.mjtRndFlag.mjRND_FOG] = 1
            frame = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(frame)
            draw.text((42,24), "NablaMimic    /    OpenSprite v5", font=title, fill="white")
            draw.text((WIDTH-42,32), "Pocket Funk    ·    100 BPM", font=label, anchor="ra", fill="white")
            draw.text((352,706), "Reference", font=label, anchor="ma", fill=blue)
            draw.text((928,706), "ONNX   /   MuJoCo", font=label, anchor="ma", fill=mint)
            draw.text((WIDTH-42,748), f"{i/50:04.1f}   /   19.2 s", font=small, anchor="ra", fill="white")
            draw.line((42,762,1060,762),fill="#486074",width=4)
            draw.line((42,762,42+1018*i/(TICKS-1),762),fill=mint,width=4)
            yield frame


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path)
    ap.add_argument("--preview", action="store_true")
    args = ap.parse_args()
    path = args.path
    if args.preview:
        next(frames(path)).save(path/"preview.png")
    else:
        ffmpeg = os.getenv("FFMPEG") or shutil.which("ffmpeg") or next(robot.UPSTREAM.glob(
            ".venv-umr/lib/python*/site-packages/imageio_ffmpeg/binaries/ffmpeg-macos-*"))
        music = XMIMIC/"policies/pocket-funk-floor/beat.wav"
        cmd = [ffmpeg,"-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24",
               "-s",f"{WIDTH}x{HEIGHT}","-r","50","-i","-","-i",music,"-c:v","libx264","-threads","4",
               "-preset","fast","-crf","17","-pix_fmt","yuv420p","-c:a","aac","-b:a","160k",
               "-movflags","+faststart",path/"pocket-funk.mp4"]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for i, frame in enumerate(frames(path)):
                if i == 205:
                    frame.save(path/"preview.png")
                proc.stdin.write(frame.tobytes())
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, cmd)
