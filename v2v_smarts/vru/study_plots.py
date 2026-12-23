"""Render synchronized four-way comparisons from study_run records."""
import os
import sys
import subprocess
import json
from pathlib import Path
from functools import lru_cache
import numpy as np
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont
from joint import ORIGIN, box, sim, CROSS

WHITE,GRAY,BG = '#f3f8fa','#abbdce','#101923'
COLORS = ['#64c3ff','#f5c163','#f88471','#6ee3b4']
FONT = '/System/Library/Fonts/Hiragino Sans GB.ttc'


@lru_cache(None)
def font(n):
    return ImageFont.truetype(FONT,n)


def point(p):
    x,y = p[:2]-ORIGIN
    return (round(136+x*10),round(427-y*10))


def background():
    road = Image.new('RGB',(400,550),'#1d3539')
    d = ImageDraw.Draw(road)
    for lane in sim.LANES.values():
        d.line([point(p) for p in lane],'#304054',43)
    for f in sim.rec.map_features:
        for key in ['road_line','road_edge']:
            if f.HasField(key):
                p = [point((q.x,q.y)) for q in getattr(f,key).polyline]
                if len(p)>1:
                    d.line(p,'#67788b' if key=='road_line' else '#a8b7c1',2)
    d.polygon([point(p) for p in CROSS.exterior.coords],fill='#526176',outline='#a4acb8')
    for x in range(8,367,20):
        y = 427+round((x-136)*.023)
        d.rectangle([x,y-19,x+9,y+19],fill='#7b899b')
    return road


def video(out,files,title,labels,name):
    runs = [json.loads(f.read_text()) for f in files]
    end = max(len(r['frames']) for r in runs)
    road = background()
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
           '-s','1712x880','-r','10','-i','-','-c:v','libx264','-crf','17','-pix_fmt','yuv420p',
           '-movflags','+faststart',str(out/(name+'.mp4'))]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for t in range(end):
            im = Image.new('RGB',(1712,880),BG)
            draw = ImageDraw.Draw(im)
            draw.text((28,20),title,WHITE,font(32))
            draw.text((1285,26),f'半速回放      {t/20:05.2f} s    /    绿灯',COLORS[3],font(23))
            for i,(r,label,c) in enumerate(zip(runs,labels,COLORS)):
                x = 26+420*i
                draw.text((x,84),label,c,font(25))
                img = road.copy()
                d = ImageDraw.Draw(img)
                index = min(t,len(r['frames'])-1)
                frame = r['frames'][index]
                for k,s in {'ego':frame['ego'],**frame['others']}.items():
                    pts = [point(p) for p in box(s).exterior.coords]
                    color = '#68d2ff' if k=='ego' else '#fcbc65' if k=='2313' else '#9aa7be'
                    if k=='2313':
                        u,v = point(s)
                        d.ellipse([u-6,v-6,u+6,v+6],color,WHITE)
                    else:
                        d.polygon(pts,color,BG,2)
                        d.line(pts[:2],WHITE,3)
                im.paste(img,(x,130))
                speed = frame['ego'][3]
                gap = '无目标' if frame['gap'] is None else f"净距 {frame['gap']:.2f} m"
                draw.text((x,695),f'{speed:5.2f} m/s      {gap}',WHITE,font(21))
                if index==len(r['frames'])-1:
                    tag = dict(clear='通过',hit='接触',timeout='超时',offroad='驶离道路')[r['status']]
                    msg = f'{tag}   {index/20:.2f} s   ·   末帧'
                elif name=='links':
                    source = frame['seen'].get('2313','hidden')
                    msg = {'local':'本车观测','v2i':'路侧消息','v2v':'车辆消息','hidden':'行人被遮挡'}[source]
                else:
                    msg = f"加速度  {frame['a']:+.2f} m/s^2"
                draw.text((x,740),msg,c,font(21))
            draw.line((26,800,1686,800),'#344b61',4)
            draw.line((26,800,26+1660*t/(end-1),800),WHITE,4)
            draw.text((26,823),'蓝色为自车，黄色为行人。画面展示仿真真值，各车按自己的可见信息规划。',GRAY,font(20))
            proc.stdin.write(im.tobytes())
            if t==45: im.save(out/(name+'.png'))
        proc.stdin.close()
        assert proc.wait()==0
    assert imageio_ffmpeg.count_frames_and_secs(str(out/(name+'.mp4')))[0]==end


def curves(out,files):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    fp=FontProperties(fname=FONT,size=13)
    fig,axes=plt.subplots(3,1,figsize=(10,8),sharex=True,constrained_layout=True)
    for f,c,label in zip(files,['#0076ac','#b5830f','#cf4328','#06845c'],['A 无行人','B 路边等待','C 固定横穿','D SMART 横穿']):
        fs=json.loads(f.read_text())['frames']
        t=np.arange(len(fs))*.05
        for ax,x,y in zip(axes,[t,t[:-1],t],[[a['ego'][3] for a in fs],[a['a'] for a in fs[:-1]],[a['gap'] for a in fs]]):
            if y[0] is not None: ax.plot(x,y,color=c,lw=1.9,label=label)
    for ax,ylabel in zip(axes,['车速 (m/s)','加速度 (m/s^2)','目标净距 (m)']):
        ax.set_ylabel(ylabel,fontproperties=fp)
        ax.grid(alpha=.2)
    axes[0].legend(prop=fp,ncol=4)
    axes[0].set_title('S1   /   12 m/s   ·   30 m   ·   种子 42',fontproperties=fp)
    axes[-1].set_xlabel('时间 (s)',fontproperties=fp)
    fig.savefig(out/'curves.png',dpi=150)
    plt.close(fig)


def heatmap(out):
    import pandas as pd
    df = pd.read_csv(out/'metrics.csv')
    assert len(df)==240
    img = Image.new('RGB',(1320,820),'#f9fafb')
    d = ImageDraw.Draw(img)
    dark = '#14334b'
    d.text((40,25),'S1    绿灯横穿    /    每格 5 个种子',dark,font(32))
    d.text((40,85),'横轴为初始距离，纵轴为初始车速。数字为对应事件的发生次数。',dark,font(21))
    for i,(g,label) in enumerate([('C','固定横穿'),('D','SMART 横穿')]):
        for j,(what,title,color) in enumerate([('hit','接触',(171,44,28)),('timeout','超时',(20,92,132))]):
            ox = 40+642*j
            oy = 145+322*i
            d.text((ox,oy),f'{g}   {label}    /    {title}',dark,font(24))
            for l,v in enumerate([8,12,16]):
                y = oy+85+l*67
                d.text((ox,y+15),f'{v} m/s',dark,font(20))
                for m,dist in enumerate([20,30,40,50]):
                    x = ox+94+m*122
                    if not l: d.text((x+32,oy+47),f'{dist} m',dark,font(19))
                    subset = df[(df.group==g)&(df.v==v)&(df.d==dist)]
                    assert len(subset)==5
                    count = int((subset.outcome==what).sum())
                    fill = tuple(round(238+(c-238)*count/5) for c in color)
                    d.rectangle([x,y,x+116,y+61],fill)
                    d.text((x+48,y+10),str(count),WHITE if count>=4 else dark,font(28))
    img.save(out/'heatmap.png')


if __name__=='__main__':
    os.environ.pop('DYLD_LIBRARY_PATH',None)
    out=Path(sys.argv[1])
    if out.name.startswith('links'):
        video(out,[out/f'{g}_12_30_42_S4_100_0.1_30.json' for g in 'CDEF'],
              'S4    遮挡过街   /   100 ms 延迟，10% 丢包，30 m 视距',
              ['C   无通信','D   V2V','E   V2I','F   V2V + V2I'],'links')
    else:
        files=[out/f'{g}_12_30_42.json' for g in 'ABCD']
        video(out,files,'S1    行人过街    /    12 m/s，30 m，种子 42',
              ['A   无行人','B   路边等待','C   固定横穿','D   SMART 横穿'],'crossing')
        curves(out,files)
        if out.name.startswith('s1_'):
            heatmap(out)
