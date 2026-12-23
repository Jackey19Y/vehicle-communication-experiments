"""Check exported model actions and render the two matched first-hop scenarios."""
import csv,sys,json,math,subprocess
from statistics import median
from pathlib import Path
from functools import lru_cache
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg

out=Path(sys.argv[1])
def read(name):
    with (out/(name+'.csv')).open() as stream:
        return list(csv.DictReader(stream))
def index(key,part):
    return {int(r['tick']):r for r in read(key+'_'+part)}
summary=read('summary')
times=[]
for item in summary:
    k=item['trial']
    frames=index(k,'frames'); actions=index(k,'actions')
    plans=index(k,'plans') if k.startswith('flow') else {}
    assert len(frames)==181 and len(actions)==180 and len(plans)==int(item['plans'])
    for i,act in actions.items():
        for r in 'ABCDELR':
            v=float(frames[i][r+'_v'])
            assert abs(v+float(act[r])*.05-float(frames[i+1][r+'_v']))<1e-6
        if act['C_source']=='Flow':
            p=plans[i-i%2]
            path=json.loads(p['path'])
            assert len(path)==80 and all(len(a)==4 and all(map(math.isfinite,a)) for a in path)
            ts=[j*.1 for j in range(1,11)]
            base=float(frames[i-i%2]['C_v'])
            a=2*sum((pos[0]-t*base)*t**2 for t,pos in zip(ts,path))/sum(t**4 for t in ts)
            assert abs(float(p['target'])-max(-6,min(a,2)))<1e-6
            v=float(frames[i]['C_v'])
            assert abs(float(act['C'])-max(-20*v,min(float(p['target']),(20-v)*20)))<1e-6
    times.extend(float(p['ms']) for p in plans.values())
    print(k,'verified',len(plans),'plans,',len(actions),'steps')
print('CPU measured calls',len(times),'median ms',median(times),'over 100ms',sum(t>100 for t in times))
keys=['flow_one','flow_relay']
fr=[index(k,'frames') for k in keys]
ac=[index(k,'actions') for k in keys]
pl=[index(k,'plans') for k in keys]
pk=[read(k+'_packets') for k in keys]
assert [r['path'] for r in pl[0].values()]==[r['path'] for r in index('flow_one_repeat','plans').values()]
assert all(p['path']==pl[0][i]['path'] for i,p in pl[1].items())
assert all(fr[0][i]==fr[1][i] for i in range(-40,29))
assert any(p['link']=='B-C' and p['received_tick']=='23' and p['used_tick']=='28' for p in pk[1])
assert ac[1][28]['C_source']=='V2V' and ac[1][27]['C_source']=='Flow'
hit=next(i for i,r in fr[0].items() if 'BC' in r['contacts'])
assert hit==92 and not any('BC' in r['contacts'] for r in fr[1].values())
print('PASS: plans repeated, actions reconstructed, B-C handoff, collision checks')
@lru_cache(None)
def font(n):return ImageFont.truetype('/System/Library/Fonts/Hiragino Sans GB.ttc',n)
white='#f0f6ff';dim='#b2c6d9';gold='#ffbd68';mint='#54e1c1';red='#ff7670'
def text(x,y,s,n=27,c=white,a='lm'):d.text((x,y),s,font=font(n),fill=c,anchor=a)
def box(x,y,w,h,c,r=7):d.rounded_rectangle((x,y,x+w,y+h),r,c)
def draw(i,u):
    global d
    im=Image.new('RGB',(1920,1080),'#091726')
    d=ImageDraw.Draw(im)
    text(66,57,'Flow-Planner  尾车跟驰   /   转发预警能否避免追尾？',42)
    text(1850,60,f'{i/20:.2f} s',44,mint,'rm')
    text(67,119,'SMARTS 闭环仿真     ·     中间车道事故     ·     B–C 初始净距 12 m     ·     车辆向右行驶',25,dim)
    for j in (0,1):
        r=fr[j][i];a=ac[j][min(139,i)]
        col=[gold,mint][j]
        y=317+340*j
        box(55,y-154,1810,317,'#11273d',18)
        text(85,y-108,['01   仅 A 通知 B','02   B 立即转发给 C'][j],31,col)
        state={'Flow':'模型轨迹跟踪','V2V':'预警制动接管','contact':'追尾后停车'}[a['C_source']]
        text(614,y-108,'C  /  '+state,27,red if 'BC' in r['contacts'] else col)
        text(1830,y-108,'C 速度  %.2f m/s      B–C 净距  %.2f m'%(float(r['C_v']),max(0,float(r['BC']))),28,white,'rm')
        box(80,y-65,1760,200,'#284056')
        for dy in (-63,132):d.line((84,y+dy,1836,y+dy),'#96afc3',3)
        for dy in (1,68):
            for x in range(96,1776,100):d.line((x,y+dy,x+46,y+dy),'#8599ae',2)
        xs={r0:round(134+float(r[r0+'_x'])*10.1) for r0 in 'ABCDELR'}
        mid=y+34
        for pair in r['contacts'].split():
            l,h=sorted(xs[r0] for r0 in pair)
            d.rounded_rectangle((l-27,mid-18,h+27,mid+18),11,'#732e38',red,3)
        for role,c in zip('ABCDELR',[white,'#7abbff',col,'#ff9670','#ffb177',dim,dim]):
            x=xs[role];cy=mid+dict(L=-65,R=65).get(role,0)
            box(x-19,cy-9,38,18,c,5)
            box(x-11,cy-7,22,14,'#162c42',3)
            box(x-6,cy-6,11,12,c,2)
            if float(a[role])<-.1:box(x-22,cy-8,5,16,'#ff403a',2)
            if role in 'ABCDE':text(x,cy+47 if role!='B' else cy-46,role,23,c,'mm')
        for p in pk[j]:
            if int(p['send_tick'])!=i:continue
            src,dst=p['link'].split('-')
            x0,x1=xs[src]-24,xs[dst]+24;x=x0+(x1-x0)*u
            d.line((x1,mid,x0,mid),'#ffda70',3)
            d.polygon([(x-11,mid),(x+8,mid-9),(x+8,mid+9)],'#ffda70')
    messages=[(0,'两组尾车均由模型控制，事故前已经开始减速。'),
              (20,'E 撞上静止的 D。A 随后制动并发出预警。'),
              (22,'B 收到首包，下方同时转发给 C。'),
              (23,'下方 C 收到预警，仍按模型轨迹行驶 0.25 秒。'),
              (28,'下方 C 切换至外部制动，上方 C 继续按模型轨迹行驶。'),
              (hit,'上方 C 追尾 B。下方未追尾，停车净距 %.2f 米。'%float(fr[1][140]['BC']))]
    text(68,907,next(m for t,m in reversed(messages) if i>=t),33)
    text(68,994,'黄色箭头为预警，红框为碰撞。仅执行纵向动作，模型只观察前车 B，预警由独立控制器处理。',24,dim)
    box(68,1040,1784,6,'#314a60',3)
    if i:box(68,1040,1784*i/140,6,mint,3)
    return im
exe=imageio_ffmpeg.get_ffmpeg_exe()
file=out/'Flow-Planner对照.mp4'
with subprocess.Popen([exe,'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','20','-i','-','-c:v','libx264','-preset','veryfast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(file)],stdin=subprocess.PIPE) as p:
    for i in range(141):
        n=40 if i==140 else 8 if 19<=i<=31 else 4 if 85<=i<=96 else 2
        steps=n if 21<=i<=30 else 1
        for q in range(steps):
            im=draw(i,(q+.5)/n)
            if i==93:im.save(out/'preview.png')
            p.stdin.write(im.tobytes()*(n//steps))
    p.stdin.close()
    assert p.wait()==0
print(imageio_ffmpeg.count_frames_and_secs(str(file)))
