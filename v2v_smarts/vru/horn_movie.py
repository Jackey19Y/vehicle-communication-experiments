"""Six synchronized views. Synthesized audio marks the bottom row only."""
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import wave

import imageio_ffmpeg
import numpy as np
from PIL import Image,ImageDraw,ImageFont

from horn_check import run,target
from joint import sim,ORIGIN,box,CROSS

BG='#0e1c29'
TEXT='#e9f3fa'
MUTED='#a8bfd1'
BLUE='#53c9fb'
YELLOW='#ffbc52'
GREEN='#61e6c0'


@lru_cache(None)
def font(n):
    return ImageFont.truetype('/System/Library/Fonts/Hiragino Sans GB.ttc',n)


def audio(path,cfg,n):
    t=np.arange(n*2400)/48000-cfg['on']/20
    duration=cfg['duration']/20
    ramp=np.clip(np.minimum(t,duration-t)/.02,0,1)
    tone=sum(np.sin(2*np.pi*f*t)+.18*np.sin(4*np.pi*f*t) for f in (405,510))
    with wave.open(str(path),'wb') as f:
        f.setparams((1,2,48000,0,'NONE',''))
        f.writeframes((tone*ramp*4900).astype('<i2').tobytes())


def movie(out,records,scene,seed):
    groups=[records[scene,s,seed,h] for h in (0,1) for s in ('none','left','right')]
    end=max(len(r['frames']) for r in groups)+16
    cfg=groups[0]['config']
    scale=8 if scene=='merge' else 9
    def point(xy):
        u,v=xy[:2]-ORIGIN
        return (round(234+scale*u),round(340-scale*v))
    road=Image.new('RGB',(462,410),'#1d383b')
    d=ImageDraw.Draw(road)
    for p in sim.LANES.values():
        d.line([point(q) for q in p],'#344455',round(scale*3.65))
    for f in sim.rec.map_features:
        for key in ['road_line','road_edge']:
            if f.HasField(key):
                pts=[point((p.x,p.y)) for p in getattr(f,key).polyline]
                if len(pts)>1: d.line(pts,'#748698',1)
    d.polygon([point(p) for p in CROSS.exterior.coords],fill='#546474')
    for x in range(240-15*scale,230+24*scale,13):
        y=340+round(.023*(x-234))
        d.rectangle([x,y-2*scale,x+6,y+2*scale],'#748494')
    title='邻车靠近' if scene=='merge' else '行人横穿'
    path=out/(scene+'.mp4')
    with tempfile.TemporaryDirectory() as tmp:
        sound=Path(tmp)/'horn.wav'
        audio(sound,cfg,end)
        cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
             '-s','1536x1080','-r','20','-i','-','-i',str(sound),'-c:a','aac','-c:v','libx264',
             '-pix_fmt','yuv420p','-crf','17','-movflags','+faststart',str(path)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as p:
            for t in range(end):
                image=Image.new('RGB',(1536,1080),BG)
                draw=ImageDraw.Draw(image)
                draw.text((22,16),f'{title}   /   转向灯与鸣笛对照',TEXT,font(29))
                draw.text((710,22),f'蓝色自车   ·   黄色目标   ·   种子 {seed}   ·   合成鸣笛仅对应下排',MUTED,font(20))
                draw.text((1410,19),f'{min(end-17,t)/20:.2f} s',TEXT,font(25))
                for i,r in enumerate(groups):
                    col=i%3
                    x=100+col*476
                    y=110+478*(i//3)
                    if i<3:
                        draw.text((x+183,66),['无转向灯','左转向灯','右转向灯'][i],TEXT,font(23))
                    if col==0:
                        draw.text((10,y+170),'鸣笛' if i else '不鸣笛',GREEN if i else TEXT,font(22))
                    pic=road.copy()
                    dr=ImageDraw.Draw(pic)
                    j=min(len(r['frames'])-1,t)
                    frame=r['frames'][j]
                    for k,color in enumerate([BLUE,YELLOW]):
                        def get(f):
                            return target(f) if k else f['ego']
                        s=get(frame)
                        dr.line([point(get(f)) for f in r['frames'][max(0,j-35):j+1]],color,3)
                        pts=[point(a) for a in box(s).exterior.coords]
                        if k and scene=='cross':
                            u,v=point(s)
                            dr.ellipse([u-5,v-5,u+5,v+5],color,TEXT)
                        else:
                            dr.polygon(pts,color,BG,1)
                            dr.line(pts[:2],TEXT,2)
                        if not k and col and j%14<7:
                            u,v=pts[col-1]
                            dr.ellipse((u-3,v-3,u+3,v+3),'#ff8122')
                    tag=''
                    if j==len(r['frames'])-1:
                        tag=dict(clear='通过',hit='接触',offroad='驶离道路',timeout='超时')[r['status']]+f'  {j/20:.2f} s'
                    elif i>=3:
                        elapsed=t-cfg['on']
                        if 0<=elapsed<cfg['duration']: tag='鸣笛中'
                        elif 0<=elapsed-cfg['delay']<cfg['response']: tag='响应规则生效'
                    if tag:
                        dr.rectangle([5,6,169,40],BG)
                        dr.text((12,9),tag,'#ff8b82' if tag.startswith('接触') else GREEN,font(20))
                    image.paste(pic,(x,y))
                    draw.text((x+4,y+413),f"车速 {frame['ego'][3]:.2f} m/s       目标净距 {frame['gap']:.2f} m",TEXT,font(20))
                p.stdin.write(image.tobytes())
                if t==42: image.save(out/(scene+'.png'))
            p.stdin.close()
            assert p.wait()==0
    assert imageio_ffmpeg.count_frames_and_secs(str(path))[0]==end
    stream=imageio_ffmpeg.read_frames(str(path))
    print(scene,end,next(stream)['audio_codec'])
    stream.close()


if __name__=='__main__':
    os.environ.pop('DYLD_LIBRARY_PATH',None)
    folder=Path(sys.argv[1])
    clips=run(folder)
    for scene in ('cross','merge'):
        movie(folder,clips,scene,int(sys.argv[2]) if len(sys.argv)>2 else 21)
