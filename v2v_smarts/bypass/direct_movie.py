"""Synchronized top-down replay from actual poses, with the original Waymo map."""
from check import out,frames,read,roles
import csv,math,subprocess,imageio_ffmpeg
from pathlib import Path
from collections import defaultdict
from PIL import Image,ImageFont,ImageDraw
from functools import lru_cache
from smarts.waymo.waymo_open_dataset.protos.scenario_pb2 import Scenario

record=Path(__file__).resolve().parents[1]/'waymo'/'motion_data_one_scenario.tfrecord'
s=Scenario.FromString(record.read_bytes()[12:-4])
cases=('oldmap','direct','midpoint')
state={k:frames(k) for k in cases}
bg=defaultdict(list)
for k in cases:
    for b in read(k,'background'):bg[k,int(b['tick'])].append(b)
navy='#0b1523' ;teal='#57e9bf';gold='#ffcd68';blue='#70b6ff';pale='#e6eff8';red='#ff7965'
colors=dict(D='#ff9b83',E=red,F1=teal,F2=gold,F3=blue)
scale=13.7
def xy(x,y):return 950+scale*(float(x)+7800),101-scale*(float(y)+6707.0)
def point(r):return xy(r['x'],r['y'])
base=Image.new('RGB',(1800,212),'#112333')
d=ImageDraw.Draw(base)
for tag,col,w in [('lane','#22384a',49),('lane','#355064',1),('road_line','#637c8d',2),('road_edge','#8396ab',3),('crosswalk','#516978',2)]:
    for m in s.map_features:
        if not m.HasField(tag):continue
        g=getattr(m,tag)
        pts=[xy(p.x,p.y) for p in (g.polygon if tag=='crosswalk' else g.polyline)]
        if len(pts)>1:d.line(pts+([pts[0]] if tag=='crosswalk' else []),col,w)
@lru_cache(None)
def font(n):return ImageFont.truetype('/System/Library/Fonts/Hiragino Sans GB.ttc',n)
def text(d,x,y,s,n=28,c=pale,a='lm'):d.text((x,y),s,font=font(n),fill=c,anchor=a)
def car(g,r,role=None):
    x,y=point(r)
    if not -120<x<1920 or not -120<y<412:return
    h=float(r['h'])
    c,v=math.cos(h),math.sin(h)
    def p(a,b):return x+a*c-b*v,y-a*v-b*c
    l,w=float(r.get('l',3.68))*scale/2,float(r.get('w',1.47))*scale/2
    col=colors.get(role,'#899dab')
    g.polygon([p(l,w),p(-l,w),p(-l,-w),p(l,-w)],col,outline='#0a1924',width=1)
    g.line([p(l*.68,-w*.75),p(l*.68,w*.75)],'#2a4557',4)
    if role:
        text(g,x-2,y,role,17,'#0a1723','mm')
        if float(r['a'] or 0)<-.7 or r['contacts']:
            for j in (-1,1):
                u,z=p(-l+3,j*w*.58)
                g.ellipse([u-3,z-3,u+3,z+3],'#ff293c','#ffe4d4')
with (out/'direct_metrics.csv').open() as f:
    metrics={(z['case'],z['role']):z for z in csv.DictReader(f)}
assert metrics['oldmap','F1']['time_s']=='6.85'
assert all(not metrics[k,'F1']['contact'] for k in ('direct','midpoint'))
assert float(metrics['midpoint','F1']['max_signed_shift'])<-2 and not metrics['midpoint','F1']['clear_s']
titles=['A   旧地图编码','B   新适配器   /   按最近点排序','C   排序对照   /   按车道中点排序']
def status(k,i,rows):
    if i<40:return '采集历史'
    if rows['F1']['contacts']:return 'F1 二次追尾'
    if i<59:return 'D 急刹'
    if float(rows['F1']['lateral'])<-1.65:return 'F1 已向右变道'
    if k=='direct' and float(rows['F1']['v'])<5:return 'F1 减速避撞'
    return '中间车道受阻'

def draw(i):
    im=Image.new('RGB',(1920,1080),navy)
    d=ImageDraw.Draw(im)
    t=float(state['direct'][i,'D']['clock'])
    text(d,60,48,'Flow-Planner 直连 SMARTS    /    地图输入对照',41)
    text(d,1858,48,f'西行  ←     场景时间   {t:.2f}  /  9.00 s',29,teal,'rm')
    d.rectangle((60,87,1860,91),'#304459')
    d.rectangle((60,87,60+1800*i/178,91),teal)
    for j,k in enumerate(cases):
        y=102+275*j
        rows={r:state[k][i,r] for r in colors}
        text(d,60,y+26,titles[j],29,[pale,gold,teal][j])
        for n,r in enumerate(roles):
            text(d,797+205*n,y+26,f"{r}    {float(rows[r]['v']):4.1f}",26,colors[r])
        text(d,1410,y+26,'m/s',23,'#a9bfd6')
        text(d,1855,y+26,status(k,i,rows),26,red if rows['F1']['contacts'] else pale,'rm')
        tile=base.copy();g=ImageDraw.Draw(tile)
        for b in bg[k,i]:car(g,b)
        for r in roles:
            if i:g.line([point(state[k][z,r]) for z in range(max(0,i-38),i+1)],colors[r],3)
        for r in colors:car(g,rows[r],r)
        if rows['D']['contacts']:
            x,u=point(rows['D'])
            g.rounded_rectangle((x-49,6,x+92,39),7,navy)
            text(g,x+22,22,'追尾占道',20,red,'mm')
        if rows['F1']['contacts']:
            x,u=point(rows['F1'])
            g.line((x,u+15,x,168),red,2)
            g.rounded_rectangle((x-82,168,x+82,205),7,navy)
            text(g,x,186,'二次追尾',22,red,'mm')
        im.paste(tile,(60,y+51))
    msg=next(m for t0,m in reversed([
        (0,'三组都直接跟踪原模型输出，初始位置、速度、随机种子完全相同。蓝色 F3 在右侧车道。'),
        (2.1,'前车 D 开始急刹。每辆车每 0.2 秒规划一次，三辆车各自使用本车观测。'),
        (3.05,'后车 E 追尾 D。两辆车停在中间车道。事故信息没有通过通信网络发送。'),
        (4.9,'比较绿色 F1 的车速。中间一组持续减速，上方一组仍在接近事故车。'),
        (6.85,'上方 F1 追尾 E。中间一组降低车速，下方 F1 逐渐向右偏移。'),
        (8.45,'中间一组的 F1 几乎停下。下方 F1 已向右变道，片段结束时仍未完全越过两辆事故车。')
    ]) if t>=t0)
    text(d,60,961,msg,29)
    text(d,60,1030,'Waymo 交通回放    /    每车单条模型轨迹    /    无外部采样引导、选轨或制动保护    /    彩线为已行驶轨迹    /    半速回放',24,'#a8c0d2')
    return im
target=out/'FlowPlanner直连SMARTS.mp4'
cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','20','-i','-','-c:v','libx264','-crf','16','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(target)]
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as p:
    for i in range(179):
        im=draw(i)
        if i==165:im.save(out/'preview.png')
        if i==178:im.save(out/'end.png')
        data=im.tobytes()
        for _ in range(42 if i==178 else 2):p.stdin.write(data)
    p.stdin.close()
    assert p.wait()==0
n,t=imageio_ffmpeg.count_frames_and_secs(str(target))
assert n==398
print(target,n,t)
