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
cases=('crash','assist')
state={k:frames(k) for k in cases}
bg=defaultdict(list)
for k in cases:
    for b in read(k,'background'):bg[k,int(b['tick'])].append(b)
with (out/'summary.csv').open() as f:
    stats={(z['case'],z['vehicle']):z for z in csv.DictReader(f)}
# Captions describe this fixed scenario. Refuse to mislabel changed experiments.
assert stats['crash','F1']['contact_s']=='6.85' and stats['assist','F1']['clear_D_s']=='8.75'
assert not stats['assist','F2']['clear_D_s'] and stats['assist','F2']['left_cross_s']=='5.45'
for role,tick in [('F1',117),('F2',84)]:
    assert state['assist'][tick,role]['source']=='assist' and state['assist'][tick-1,role]['source']!='assist'
assert all(not stats['assist',r]['contact_s'] for r in roles)
navy='#0b1523' ;teal='#57e9bf';gold='#ffcd68';blue='#70b6ff';pale='#e6eff8';red='#ff7965'
colors=dict(D='#ff9b83',E=red,F1=teal,F2=gold,F3=blue)
scale=14.3
def xy(x,y):return 879+scale*(float(x)+7800),141-scale*(float(y)+6707.0)
def point(r):return xy(r['x'],r['y'])
base=Image.new('RGB',(1800,292),'#112333')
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
def draw(i):
    im=Image.new('RGB',(1920,1080),navy)
    d=ImageDraw.Draw(im)
    clock=float(state['crash'][i,'D']['clock'])
    text(d,60,52,'Waymo   /   中间车道追尾后，三辆车如何反应？',42)
    text(d,1858,52,f'西行  ←     场景时间   {clock:04.2f}  /  9.00 s',30,teal,'rm')
    d.rounded_rectangle((60,98,1860,103),2,'#304459')
    d.rounded_rectangle((60,98,60+1800*i/178,103),2,teal)
    for j,k in enumerate(cases):
        top=118+397*j
        rows={r:state[k][i,r] for r in colors}
        text(d,60,top+29,['A    Flow-Planner 直接跟踪','B    Flow-Planner ＋ 让行与转向辅助'][j],31,[pale,teal][j])
        for ix,r in enumerate(roles):
            text(d,880+224*ix,top+29,f"{r}    {float(rows[r]['v']):4.1f}",29,colors[r])
        text(d,1540,top+29,'m/s',23,'#aac0d4')
        label='积累历史' if i<40 else '前车制动' if i<59 else '前方追尾'
        if rows['F1']['contacts']:label='F1 二次追尾'
        elif j and rows['F1']['source']=='assist':
            label='F1 完全通过' if float(rows['F1']['progress'])>float(rows['D']['progress'])+3.68 else 'F1 向左绕行'
        elif j and rows['F2']['source']=='assist':label='F2 先换道'
        elif j and rows['F1']['source']=='yield' and i>=59:label='F1 等待空隙'
        text(d,1855,top+29,label,26,red if rows['F1']['contacts'] else pale,'rm')
        tile=base.copy();g=ImageDraw.Draw(tile)
        for b in bg[k,i]:car(g,b)
        for r in roles:
            if i:g.line([point(state[k][z,r]) for z in range(max(0,i-35),i+1)],colors[r],3)
        for r in colors:car(g,rows[r],r)
        if rows['D']['contacts']:
            u,y=point(rows['D'])
            g.line((u,y-14,u,46),red,2)
            g.rounded_rectangle((u-83,10,u+83,48),7,navy)
            text(g,u,29,'追尾占道',23,red,'mm')
        if rows['F1']['contacts']:
            u,y=point(rows['F1'])
            g.line((u,y+15,u,240),red,2)
            g.rounded_rectangle((u-92,240,u+92,280),7,navy)
            text(g,u,260,'二次碰撞',23,red,'mm')
        im.paste(tile,(60,top+68))
    msg=next(m for t,m in reversed([
        (0,'F1、F2 在中间车道跟车，F3 在右侧车道。三辆车先直行 2 秒，积累各自的观测历史。'),
        (40,'三辆车开始独立规划。中间车道的 D 急刹，后车 E 继续以 5 m/s 行驶。'),
        (59,'E 追尾 D。下方的 F1 正在让行，左侧车道有一辆灰色回放车从后方接近。'),
        (84,'下方的 F2 先向左变道。F1 仍在等待灰色回放车从左侧通过。'),
        (117,'下方的 F1 开始向左绕行，转向由外加控制器接管，车速仍跟踪模型输出。'),
        (135,'上方的 F1 追尾 E，接触时车速为 %.2f m/s。F2 继续减速，右侧的 F3 沿原车道通过。'%float(stats['crash','F1']['contact_v_mps'])),
        (173,'下方的 F1 已完全越过两辆事故车。F2 已进入左侧车道，到片段结束时仍在通过事故区。')
    ]) if i>=t)
    text(d,60,951,msg,31)
    text(d,60,1025,'SMARTS 干预仿真    /    无车间通信    /    珊瑚色 D、E 为脚本车，灰色为 Waymo 历史交通    /    轨迹为实测位置    /    半速回放',24,'#a8c0d2')
    return im
target=out/'Waymo追尾绕行对照.mp4'
cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','20','-i','-','-c:v','libx264','-crf','16','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(target)]
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as p:
    for i in range(179):
        im=draw(i)
        if i==158:im.save(out/'preview.png')
        if i==178:im.save(out/'end.png')
        data=im.tobytes()
        for _ in range(42 if i==178 else 2):p.stdin.write(data)
    p.stdin.close()
    assert p.wait()==0
n,t=imageio_ffmpeg.count_frames_and_secs(str(target))
assert n==398
print(target,n,t)
