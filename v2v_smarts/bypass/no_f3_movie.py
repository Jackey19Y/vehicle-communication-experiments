"""Render four synchronized SMARTS recordings from their logged poses."""
from no_f3_check import out,base,frames,read,stats
from pathlib import Path
from collections import defaultdict
from functools import lru_cache
import subprocess,math,imageio_ffmpeg
from PIL import Image,ImageDraw,ImageFont
from smarts.waymo.waymo_open_dataset.protos.scenario_pb2 import Scenario

record=Path(__file__).resolve().parents[1]/'waymo'/'motion_data_one_scenario.tfrecord'
scene=Scenario.FromString(record.read_bytes()[12:-4])
navy='#091522';fg='#edf4fc';dim='#adc3d8';teal='#65f2c1';gold='#ffce76';blue='#78baff'
colors=dict(D='#ff9f88',E='#ff836e',F1=teal,F2=gold,F3=blue)
rows=[]
for mode,group in [('direct','B   最近点排序'),('midpoint','C   中点排序')]:
    for folder in (base,out):
        fs=frames(folder,mode)
        bg=defaultdict(list)
        for r in read(folder,mode,'background'):bg[int(r['tick'])].append(r)
        rows.append((group,folder==base,fs,bg,stats(fs,'F1')))
scale=13.75
def xy(x,y):return (952+scale*(float(x)+7800),79-scale*(float(y)+6707))
def pos(r):return xy(r['x'],r['y'])
@lru_cache(None)
def font(n):return ImageFont.truetype('/System/Library/Fonts/Hiragino Sans GB.ttc',n)
def label(d,x,y,s,n=24,c=fg,anchor='lm'):d.text((x,y),s,fill=c,font=font(n),anchor=anchor)
road=Image.new('RGB',(1800,158),'#112333')
d=ImageDraw.Draw(road)
for tag,col,w in [('lane','#243b4f',49),('lane','#3c566a',1),('road_line','#648093',2),('road_edge','#8396ab',3),('crosswalk','#506775',2)]:
    for f in scene.map_features:
        if not f.HasField(tag):continue
        g=getattr(f,tag)
        pts=[xy(p.x,p.y) for p in (g.polygon if tag=='crosswalk' else g.polyline)]
        if len(pts)>1:d.line(pts+([pts[0]] if tag=='crosswalk' else []),col,w)
def car(d,r,k=None):
    x,y=pos(r)
    if not -120<x<1920 or not -120<y<278:return
    h=float(r['h']);c=math.cos(h);s=math.sin(h)
    l=float(r.get('l',3.68))*scale/2;w=float(r.get('w',1.47))*scale/2
    def point(u,v):return x+c*u-s*v,y-s*u-c*v
    d.polygon([point(l,w),point(-l,w),point(-l,-w),point(l,-w)],colors.get(k,'#8098a9'),navy)
    d.line([point(.7*l,-.7*w),point(.7*l,.7*w)],'#344858',3)
    if k:label(d,x-1,y,k,17,navy,'mm')
    if k and (float(r['a'] or 0)<-.7 or r['contacts']):
        for side in (-1,1):
            X,Y=point(-l+3,side*w*.58)
            d.ellipse((X-3,Y-3,X+3,Y+3),'#fb3944','#ffdddd')
def draw(t):
    im=Image.new('RGB',(1920,1080),navy);d=ImageDraw.Draw(im)
    clock=float(rows[0][2][t,'F1']['clock'])
    label(d,60,50,'移除右侧 F3 后，F1 会绕行吗？',41)
    label(d,1860,50,f'Waymo    /    Flow-Planner × SMARTS      ·      种子 42      ·      {clock:.2f} / 9.00 s',26,dim,'rm')
    d.rectangle((60,92,1860,96),'#2e455b');d.rectangle((60,92,60+1800*t/178,96),teal)
    for j,(group,has,fs,bg,m) in enumerate(rows):
        y=108+j*216
        f=fs[t,'F1'];lat=float(f['lateral']);v=float(f['v'])
        label(d,60,y+24,group,28,gold if j<2 else teal)
        label(d,325,y+24,'保留 F3' if has else '移除 F3',26,blue if has else fg)
        label(d,713,y+24,f'F1    {v:5.2f} m/s',25,teal)
        label(d,1030,y+24,('右偏' if lat<0 else '左偏')+f'   {abs(lat):.2f} m',25)
        status='采集历史' if t<40 else '前车急刹' if t<59 else '中间车道受阻'
        if t>=59 and v<2:status='原车道减速'
        if lat< -1.65:status='已向右越线，尚未通过'
        if m['clear_s'] and clock>=float(m['clear_s']):status='已完全通过事故车'
        label(d,1858,y+24,status,25,teal if status.startswith('已完全') else fg,'rm')
        tile=road.copy();g=ImageDraw.Draw(tile)
        for r in bg[t]:car(g,r)
        for k in colors:
            if (t,k) not in fs:continue
            if t:g.line([pos(fs[u,k]) for u in range(max(0,t-58),t+1)],colors[k],4 if k=='F1' else 2)
        for k in colors:
            if (t,k) in fs:car(g,fs[t,k],k)
        im.paste(tile,(60,y+50))
    label(d,60,997,'←  向左行驶，右侧车道在上方     /     绿色 F1 为观察车，蓝色 F3 为对照车     /     2.10 秒 D 急刹，3.05 秒 E 追尾',25)
    label(d,60,1049,'四组同步半速回放    ·    彩线为已行驶轨迹    ·    完全通过以 F1 车尾越过两辆事故车最前端为准    ·    未接入通信或外部让行控制',23,dim)
    return im
target=out/'F3_comparison.mp4'
cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','20','-i','-','-c:v','libx264','-crf','16','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(target)]
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as p:
    for t in range(179):
        im=draw(t)
        if t==178:
            im.save(out/'F3_final.png')
            im.resize((960,540)).save(out/'review.png')
        data=im.tobytes()
        for _ in range(42 if t==178 else 2):p.stdin.write(data)
    p.stdin.close()
    assert p.wait()==0
n,secs=imageio_ffmpeg.count_frames_and_secs(str(target))
assert n==398
print(target,n,secs)
