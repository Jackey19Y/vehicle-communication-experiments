"""Render the paired north-arm experiment from saved states, without re-inference."""
import csv
from functools import lru_cache
import os
import subprocess

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont
from check import load, verify, state
from joint import ROOT, VRU, ORIGIN, CROSS, box, sim, signal_colors, Path, sys

COLORS = {0:'#42c9ff',2313:'#ffbc56',2320:'#ff8196',2401:'#6fe3b2'}
WHITE, GRAY = '#f4f7fb', '#a9bdd0'


@lru_cache(None)
def font(size):
    return ImageFont.truetype('/System/Library/Fonts/Hiragino Sans GB.ttc',size)


def render(out):
    verify(out)
    groups = [load(out/g) for g in ['reference','joint']]
    background = {}
    with (out/'joint/background.csv').open() as f:
        for row in csv.DictReader(f):
            background.setdefault(round(float(row['clock'])*20),[]).append(state(row))
    scale = 16 if state(groups[0][2][0])[1] < -6655 else 11
    def xy(p):
        x,y = p[:2]-ORIGIN
        return (round(350+x*scale),round(548-y*scale))
    road = Image.new('RGB',(700,700),'#18242d')
    d = ImageDraw.Draw(road)
    for lane in sim.LANES.values():
        d.line([xy(p) for p in lane], '#293949',round(3.3*scale))
    for f in sim.rec.map_features:
        for key in ['road_line','road_edge']:
            if f.HasField(key):
                pts = [xy((p.x,p.y)) for p in getattr(f,key).polyline]
                if len(pts)>1:
                    d.line(pts,'#516579' if key=='road_line' else '#8294a2',2)
    d.polygon([xy(p) for p in CROSS.exterior.coords],fill='#455569',outline='#a5afbc',width=2)
    right,left,bottom,end = [xy(p) for p in list(CROSS.exterior.coords)[:4]]
    for x in range(left[0]+6,right[0]-12,24):
        f = (x-left[0])/(right[0]-left[0])
        y1 = round(left[1]+f*(right[1]-left[1]))
        y2 = round(bottom[1]+f*(end[1]-bottom[1]))
        d.rectangle([x,y1+3,x+10,y2-3], fill='#667686')
    film = Image.new('RGB',(1480,980),'#0c141e')
    text = ImageDraw.Draw(film).text
    text((32,18),'Waymo    /    590 号人行横道',WHITE,font(32))
    for x,k,title in zip([595,875,1065,1255],COLORS,['Flow-Planner 自车','行人 2313','行人 2320','骑行者 2401']):
        text((x,26),title,COLORS[k],font(21))
    for x,label in [(28,'A    历史回放与外推'),(752,'B    SMART 联合闭环')]:
        text((x,82),label,WHITE,font(25))
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
           '-s','1480x980','-r','10','-i','-','-c:v','libx264','-crf','17','-pix_fmt','yuv420p',
           '-movflags','+faststart',str(out/'comparison.mp4')]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,env={k:v for k,v in os.environ.items()
                           if k!='DYLD_LIBRARY_PATH'}) as proc:
        for t in range(2,181):
            im = film.copy()
            draw = ImageDraw.Draw(im)
            for x,data in zip([28,752],groups):
                panel = road.copy()
                d = ImageDraw.Draw(panel)
                for a in background.get(t,[]):
                    d.polygon([xy(p) for p in box(a).exterior.coords],fill='#73899a',outline='#93a9bd')
                for k,c in COLORS.items():
                    row = data[t][k]
                    a = state(row)
                    d.line([xy(state(data[j][k])) for j in range(max(2,t-50),t+1)],c,3)
                    pts = [xy(p) for p in box(a).exterior.coords]
                    if k in (2313,2320):
                        u,v = xy(a)
                        d.ellipse([u-7,v-7,u+7,v+7],c,'#101820',2)
                    else:
                        d.polygon(pts,fill=c,outline='#121c26',width=2)
                        d.line(pts[:2],WHITE,3)
                im.paste(panel,(x,125))
                gap = min(float(data[t][j]['gap']) for j in VRU)
                speed = float(data[t][0]['v'])
                draw.text((x,841),f'自车速度   {speed:.2f} m/s       最近目标净距   {gap:.2f} m',WHITE,font(23))
            lamp = '红灯' if signal_colors(sim.rec,t/20).get(449)==2 else '灯态未知'
            draw.text((1210,82),f'{lamp}    {t/20:4.2f} s',WHITE,font(23))
            draw.text((28,899),'骑行者记录缺帧时按速度外推，3.2 秒后持续外推',GRAY,font(21))
            draw.text((752,899),'2.0 秒起由 SMART 生成三名目标的运动轨迹',GRAY,font(21))
            draw.line((28,950,1452,950),'#344556',5)
            draw.line((28,950,28+int(1424*(t-2)/178),950),COLORS[0],5)
            proc.stdin.write(im.tobytes())
            if t==154:
                im.save(out/'preview.png')
        proc.stdin.close()
        assert proc.wait()==0
    assert imageio_ffmpeg.count_frames_and_secs(str(out/'comparison.mp4'))[0]==179


if __name__=='__main__':
    os.environ.pop('DYLD_LIBRARY_PATH', None)
    for directory in sys.argv[1:]:
        render(Path(directory))
