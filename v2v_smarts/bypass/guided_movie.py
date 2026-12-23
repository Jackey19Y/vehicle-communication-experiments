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
cases=('baseline','brake','guided')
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
with (out/'metrics.csv').open() as f:
    metrics={(z['case'],z['role']):z for z in csv.DictReader(f)}
assert metrics['baseline','F1']['contact_s']=='6.9'
assert all(metrics['brake',k]['stop_s'] and metrics['guided',k]['clear_s'] for k in ('F1','F2'))
assert metrics['guided','F1']['direction']=='right' and metrics['guided','F2']['direction']=='left'
titles=['A   直接跟踪模型轨迹','B   仅加制动保护','C   采样引导 ＋ 制动保护']
def status(k,i,rows):
    if i<40:return '采集历史'
    if rows['F1']['contacts']:return 'F1 二次追尾'
    if i<59:return 'D 急刹'
    if k=='brake':
        if all(float(rows[r]['v'])<.001 for r in roles[:2]):return '两车停稳'
        if rows['F1']['source']=='brake' or float(rows['F1']['v'])<5:return '制动减速'
    if k=='guided':
        if float(rows['F2']['clock'])>=float(metrics[k,'F2']['clear_s']):return '两车已通过'
        if float(rows['F1']['clock'])>=float(metrics[k,'F1']['clear_s']):return 'F1 已通过'
        return 'F1 向右，F2 向左' if i>=80 else 'F1 向右'
    return '中间车道受阻'

def draw(i):
    im=Image.new('RGB',(1920,1080),navy)
    d=ImageDraw.Draw(im)
    t=float(state['guided'][i,'D']['clock'])
    text(d,60,48,'Flow-Planner    /    追尾占道后的三组反应',41)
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
        (0,'三组共用相同地图、初始车流和随机种子。F1、F2 位于中间车道，F3 在右侧车道。'),
        (2.1,'前车 D 急刹，E 继续前进。引导组从本车观测中识别低速障碍，开始评估可用车道。'),
        (3.05,'E 追尾 D。下方 F1 通过右侧空隙，F3 仍在右侧车道跟进。'),
        (4.1,'F2 选择左侧车道。两车分别依据自己的观测规划，未交换消息。'),
        (5.4,'引导组的 F2 换道时触发纵向制动保护，转向仍跟踪引导后的模型轨迹。'),
        (6.9,'上方 F1 追尾 E，同一时刻下方 F1 已完全越过事故车。中间一组继续制动。'),
        (8.75,'引导组 F1、F2 已分别从右、左两侧绕过，F3 沿原道通过。仅加制动保护时，F1 和 F2 停在后方。')
    ]) if t>=t0)
    text(d,60,961,msg,29)
    text(d,60,1030,'Waymo 片段上的 SMARTS 干预仿真    /    灰色为历史交通，D、E 为脚本车    /    无车间通信    /    彩线为已行驶轨迹    /    半速回放',24,'#a8c0d2')
    return im
target=out/'Waymo追尾绕行修复对照.mp4'
cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','20','-i','-','-c:v','libx264','-crf','16','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(target)]
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as p:
    for i in range(179):
        im=draw(i)
        if i==146:im.save(out/'preview.png')
        if i==178:im.save(out/'end.png')
        data=im.tobytes()
        for _ in range(42 if i==178 else 2):p.stdin.write(data)
    p.stdin.close()
    assert p.wait()==0
n,t=imageio_ffmpeg.count_frames_and_secs(str(target))
assert n==398
print(target,n,t)
