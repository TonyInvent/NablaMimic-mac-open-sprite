"""Show full-speed excerpts of every 50 Hz LAFAN1 reference and its ONNX rollout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

from .assets import robot
from .nine_video import W, H, PANEL, FPS, studio, font

BG, TEXT, FAINT, RULE = '#0b1321', '#f5f8ff', '#aebed1', '#304054'
BLUE, MINT = '#82caff', '#6cedca'
CH = '/System/Library/Fonts/Hiragino Sans GB.ttc'
CN, HEAVY, LABEL, BIG = [ImageFont.truetype(CH, size, index=style) for size,style in
                         ((24,0),(42,2),(29,2),(55,2))]
SM, MD, NUMBER, HERO = font(23),font(29),font(43,0),font(90,0)
MONO = ImageFont.truetype('/System/Library/Fonts/Menlo.ttc',30)
GROUPS = {'dance':'舞蹈','jumps':'跳跃','fight':'格斗','fightAndSports':'格斗与运动',
          'fallAndGetUp':'跌倒与起身','run':'跑步','sprint':'冲刺','walk':'行走'}
LENGTH = {'dance':5,'jumps':5,'fight':5,'fightAndSports':5,'fallAndGetUp':8,
          'run':4,'sprint':4,'walk':3.5}
END_FRAMES = 6*FPS


def select(q, group, ordinal):
    """Rank excerpts by reference motion alone, independent of policy performance."""
    n = int(FPS*LENGTH[group])
    z = q[:,2].astype(float)
    speed = np.linalg.norm(np.gradient(q[:,:2],axis=0),axis=1)*FPS
    activity = np.abs(np.gradient(q[:,7:],axis=0)).clip(0,.12).mean(1)*FPS
    def smooth(x, width):
        return uniform_filter1d(x, width, mode='nearest')
    index = np.arange(n//2+50,len(q)-n//2-50,5)
    score = smooth(activity,n)[index]
    if group == 'fallAndGetUp':
        ground = smooth(z,22)
        lo = np.minimum.reduce([ground[index+k] for k in range(-90,91,10)])
        up = smooth(z,40)
        score = (4*np.minimum(up[index-164],up[index+164]) + 3*up[index+162]
                 - 6*lo + .25*score + smooth((z<.22).astype(float),100)[index])
    elif group=='jumps':
        score = 4*smooth(z,8)[index]+.5*score+smooth(abs(np.gradient(z))*50,100)[index]
    elif group in ('walk','run','sprint'):
        score = (.35*score + smooth(speed,n)[index] + 1.7*smooth(z,n)[index])
        if group=='walk' and ordinal%3==1:
            score += .8*(1-np.linalg.norm(q[index+75,:2]-q[index-75,:2],axis=1)/
                         (smooth(speed,150)[index]*3+.01))
    else:
        score += .25*smooth(abs(np.gradient(z))*50,n)[index]
    i = int(index[score.argmax()])
    window = q[i-50:i+51]
    w,x,y,v = window[:,3:7].T
    direction = (1-2*(y*y+v*v)) + 2j*(w*v+x*y)
    if group == 'fallAndGetUp':
        direction = ((q[i+155,3]+1j*q[i+155,6])**2)
    heading = np.angle(np.mean(direction),deg=True)
    angle = {'walk':62,'run':68,'sprint':76,'fallAndGetUp':55,'jumps':45}.get(group,32)
    view = heading+180+(-1 if ordinal%2 else 1)*(angle-(ordinal%3)*9)
    return i-n//2,n,float(view)


def load(path):
    spec = json.loads((path/'contract.json').read_text())
    rows = json.loads((path/'replay.json').read_text())
    for name,key in [('actor.onnx','sha256'),('reference.npz','reference_sha256')]:
        if hashlib.sha256((path/name).read_bytes()).hexdigest()!=spec['onnx'][key]:
            raise ValueError(name)
    if spec['robot']['asset_revision']!=robot.source.ASSET_REVISION:
        raise ValueError('Asset mismatch')
    if len(rows)!=40 or [r['clip'] for r in rows]!=list(spec['clips']):
        raise ValueError('Expected the 40 complete LAFAN1 recordings')
    with np.load(path/'reference.npz') as ref, np.load(path/'replay.npz') as actual:
        q = ref['qpos']
        for r in rows:
            name = r['clip']
            info = spec['clips'][name]
            if not r['completed'] or r['steps']!=info['steps'] or r['total']!=r['steps']:
                raise ValueError(name)
            a = actual[name]
            t = q[info['start']:info['start']+r['steps']+1]
            if a.shape!=t.shape or not np.isfinite(a).all():
                raise ValueError(name)
            np.testing.assert_allclose(a[0],t[0],atol=1e-6)
            e = np.linalg.norm(a[:,:3]-t[:,:3],axis=1)
            err = np.rad2deg(np.abs(a[:,7:]-t[:,7:]).mean(1))
            np.testing.assert_allclose([e[-1],e.max(),err[1:].mean()],
                       [r['pelvis_final_error_m'],r['pelvis_max_error_m'],r['joint_mae_deg']],atol=1e-5)
            group = re.match('[a-zA-Z]+',name)[0]
            r.update(group=group, target=t, actual=a, error=e, mae=err)
    rows.sort(key=lambda r:list(GROUPS).index(r['group']))
    offset=0
    for k,r in enumerate(rows):
        start,n,angle = select(r['target'],r['group'],k)
        r.update(start=start,n=n,angle=angle,offset=offset)
        offset += n
    return rows,spec['provenance']['update']


def stamp(frame):
    seconds = frame//FPS
    return f'{seconds//60:02d}:{seconds%60:02d}.{(frame%FPS)*2:02d}'


def canvas(rows,k,update):
    r=rows[k]
    img=Image.new('RGB',(W,H),BG)
    d=ImageDraw.Draw(img)
    d.text((50,27),'NablaMimic    /    OpenSprite v5    /    LAFAN1',font=SM,fill=FAINT)
    d.text((49,85),f'{k+1:02}',font=NUMBER,fill=BLUE,anchor='lm')
    d.text((133,86),GROUPS[r['group']],font=HEAVY,fill=TEXT,anchor='lm')
    x = 165+len(GROUPS[r['group']])*43
    d.text((x,90),r['clip'],font=MD,fill=FAINT,anchor='lm')
    d.text((W-52,28),f'ONNX     /     UPDATE  {update:,}     /     50 Hz     /     1.0×',font=SM,fill=FAINT,anchor='ra')
    for j in range(40):
        x=W-52-(40-j)*20
        d.rounded_rectangle((x,86,x+14,93),2,fill=MINT if j<k else TEXT if j==k else RULE)
    for x,s in [(50,'原片时间'),(695,'关节平均误差'),(1300,'骨盆位置偏差')]:
        d.text((x,1021),s,font=CN,fill=FAINT,anchor='lm')
    d.line((645,998,645,1044),fill=RULE,width=2)
    d.line((1250,998,1250,1044),fill=RULE,width=2)
    d.rectangle((50,962,W-50,966),fill=RULE)
    return img


def render_shot(renderer,m,data,cam,rows,k,update,indices):
    r = rows[k]
    cam.azimuth = r['angle']
    cam.elevation = -13 if r['group']=='fallAndGetUp' else -10
    cam.distance = 1.78 if r['group'] in ('jumps','dance','fightAndSports','fallAndGetUp') else 1.67
    a,b = r['target'],r['actual']
    centers = [gaussian_filter1d(q[:,:2],6,axis=0) for q in (a,b)]
    height = gaussian_filter1d(np.clip((a[:,2]+b[:,2])*.5,.08,.48),14)
    board = canvas(rows,k,update)
    for f in indices:
        i = r['start']+f
        img = board.copy()
        # Shared camera orientation and scale, separate horizontal tracking.
        for side,q in enumerate((a,b)):
            cam.lookat[:] = [*centers[side][i], .49-.50*max(0,.43-height[i])]
            data.qpos[:] = q[i]
            mj.mj_forward(m,data)
            renderer.update_scene(data,camera=cam)
            sc=renderer.scene
            sc.flags[mj.mjtRndFlag.mjRND_FOG]=1
            if not side:
                for g in sc.geoms[:sc.ngeom]:
                    if g.category==mj.mjtCatBit.mjCAT_DYNAMIC:
                        g.rgba[:3]=.48*g.rgba[:3]+[.045,.28,.51]
            img.paste(Image.fromarray(renderer.render()), (side*W//2,132))
        d = ImageDraw.Draw(img)
        for x,s,color in [(50,'参考动作',BLUE),(1010,'仿真回放',MINT)]:
            d.rounded_rectangle((x,169,x+7,198),3,fill=color)
            d.text((x+23,184),s,font=LABEL,fill=color,anchor='lm')
        d.line((W//2,132,W//2,944),fill=RULE,width=2)
        d.rectangle((50,962,50+(W-100)*(f+1)/r['n'],966),fill=MINT)
        d.text((595,1022),stamp(i)+' / '+stamp(r['steps']),font=MONO,fill=TEXT,anchor='rm')
        d.text((1195,1022),f"{r['mae'][i]:.1f}°",font=MONO,fill=TEXT,anchor='rm')
        d.text((W-52,1022),f"{r['error'][i]:.2f} m",font=MONO,fill=TEXT,anchor='rm')
        yield img


def results(rows,update):
    img=Image.new('RGB',(W,H),BG)
    d=ImageDraw.Draw(img)
    d.text((130,99),'NablaMimic    /    OpenSprite v5    /    LAFAN1',font=MD,fill=BLUE)
    d.text((1790,99),f'ONNX     /     UPDATE  {update:,}',font=MD,fill=FAINT,anchor='ra')
    d.text((125,232),'40 / 40',font=HERO,fill=MINT,anchor='lm')
    d.text((545,234),'全部动作完成仿真回放',font=BIG,fill=TEXT,anchor='lm')
    d.line((130,335,1790,335),fill=RULE,width=2)
    for j,(group,title) in enumerate(GROUPS.items()):
        x,y=130+(j%2)*865,407+(j//2)*90
        n=sum(r['group']==group for r in rows)
        d.text((x,y),title,font=LABEL,fill=TEXT,anchor='lm')
        d.text((x+785,y),f'{n} / {n}',font=MONO,fill=MINT,anchor='rm')
        d.line((x,y+43,x+785,y+43),fill=RULE,width=2)
    for x,label,value in [(130,'累计控制步数',f"{sum(r['steps'] for r in rows):,}"),
                          (700,'关节平均误差',f"{np.mean([r['joint_mae_deg'] for r in rows]):.2f}°"),
                          (1270,'骨盆终点偏差中位数',f"{np.median([r['pelvis_final_error_m'] for r in rows]):.2f} m")]:
        d.text((x,790),label,font=CN,fill=FAINT)
        d.text((x,834),value,font=NUMBER,fill=TEXT)
    d.text((130,958),'统计基于完整训练动作的仿真回放。视频为原速节选，左右镜头各自跟随机器人。',font=CN,fill=FAINT)
    return img


def write_index(rows,update,out):
    info=[{key:r[key] for key in ('clip','offset','start','n','angle')} for r in rows]
    (out/'excerpts.json').write_text(json.dumps(dict(update=update,fps=FPS,clips=info),indent=2)+'\n')


def render(path,out,preview):
    rows,update=load(path)
    out.mkdir(exist_ok=True,parents=True)
    m=studio()
    data,cam=mj.MjData(m),mj.MjvCamera()
    final=results(rows,update)
    count=sum(r['n'] for r in rows)
    ffmpeg=os.getenv('FFMPEG') or shutil.which('ffmpeg') or next(robot.UPSTREAM.glob(
        '.venv-umr/lib/python*/site-packages/imageio_ffmpeg/binaries/ffmpeg-macos-*'))
    with mj.Renderer(m,height=PANEL,width=W//2) as renderer, TemporaryDirectory(dir=out) as tmp:
        def shot(k,indices):
            return render_shot(renderer,m,data,cam,rows,k,update,indices)
        if preview:
            sheet=Image.new('RGB',(4*416,10*234),BG)
            for k,r in enumerate(rows):
                img=next(shot(k,[r['n']//2]))
                sheet.paste(img.resize((416,234)),(416*(k%4),234*(k//4)))
                if k==1:
                    img.save(out/'sample.png')
            sheet.save(out/'check.jpg',quality=92)
            final.save(out/'summary.png')
            return
        movie=Path(tmp)/'opensprite-lafan40.mp4'
        meta=Path(tmp)/'chapters.txt'
        lines=[';FFMETADATA1',f'title=NablaMimic | OpenSprite v5 | LAFAN1 | Update {update}']
        for r in rows+[dict(clip='Results',offset=count,n=END_FRAMES)]:
            lines+=['[CHAPTER]',f'TIMEBASE=1/{FPS}',f"START={r['offset']}",
                    f"END={r['offset']+r['n']}",'title='+r['clip']]
        meta.write_text('\n'.join(lines)+'\n')
        cmd=[ffmpeg,'-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}',
             '-r',str(FPS),'-i','-','-f','ffmetadata','-i',meta,'-map','0:v','-map_metadata','1',
             '-map_chapters','1','-c:v','libx264','-threads','6','-preset','veryfast','-crf','17',
             '-pix_fmt','yuv420p','-movflags','+faststart',movie]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
            for k,r in enumerate(rows):
                for img in shot(k,range(r['n'])):
                    proc.stdin.write(img.tobytes())
                print(k+1,r['clip'],stamp(r['offset']),stamp(r['start']),flush=True)
            raw=final.tobytes()
            for _ in range(END_FRAMES):
                proc.stdin.write(raw)
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode,cmd)
        movie.replace(out/movie.name)
        write_index(rows,update,out)
        print('Frames',count+END_FRAMES,'duration',stamp(count+END_FRAMES))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path',type=Path)
    parser.add_argument('--preview',action='store_true')
    args=parser.parse_args()
    render(args.path,args.path/'video',args.preview)
