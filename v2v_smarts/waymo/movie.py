from check import out,fs,ac,bg,ps,res,select
from smarts.waymo.waymo_open_dataset.protos.scenario_pb2 import Scenario
from pathlib import Path
import math,subprocess,imageio_ffmpeg
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
s=Scenario.FromString((Path(__file__).parent/'motion_data_one_scenario.tfrecord').read_bytes()[12:-4])
def xy(x,y):return 951+(float(x)+7790)*21,163-(float(y)+6703.6)*21
base=Image.new('RGB',(1800,320),'#122235')
d=ImageDraw.Draw(base)
for tag,col,w in [('lane','#243c50',69),('lane','#344d62',1),('road_line','#657d90',2),('road_edge','#98aabb',3),('crosswalk','#668094',2)]:
 for m in s.map_features:
    if not m.HasField(tag):continue
    g=getattr(m,tag)
    pts=[xy(p.x,p.y) for p in (g.polygon if tag=='crosswalk' else g.polyline)]
    if len(pts)>1:d.line(pts+([pts[0]] if tag=='crosswalk' else []),col,w)
@lru_cache(None)
def font(n):return ImageFont.truetype('/System/Library/Fonts/Hiragino Sans GB.ttc',n)
def text(d,x,y,s,n=27,c='#f0f6ff',a='lm'):d.text((x,y),s,font=font(n),fill=c,anchor=a)
def car(d,x,y,h,l,w,c,on=False):
    u,v=-math.sin(float(h)),-math.cos(float(h))
    def coord(a,b):return x+u*a-v*b,y+v*a+u*b
    l,w=float(l)*10.5,float(w)*10.5
    d.polygon([coord(l,w),coord(-l,w),coord(-l,-w),coord(l,-w)],c,outline='#091928',width=2)
    d.line([coord(.46*l,-.77*w),coord(.46*l,.77*w)],'#112334',max(2,int(l*.18)))
    if on:
        for b in (-.64*w,.64*w):
            X,Y=coord(-l,b);d.ellipse((X-6,Y-6,X+6,Y+6),'#ff3948','#ffbdb1')
cases=['one','relay']
rows={k:select(fs,k) for k in cases}
back={}
for r in bg:back.setdefault((r['case'],int(r['tick'])),[]).append(r)
brakes={(r['case'],int(r['tick']),r['role']) for r in ac if float(r['acc'])<0}
mint='#57e2c1';gold='#ffbf72'
def draw(i,u):
 im=Image.new('RGB',(1920,1080),'#091524')
 d=ImageDraw.Draw(im)
 text(d,60,52,'Waymo 路口   /   三车制动预警对照',43)
 text(d,1860,51,f'接管后  {i/20:.2f} s     ·     西行  ←',30,mint,'rm')
 for j,k in enumerate(cases):
    r=rows[k][i];col=[gold,mint][j];y=115+j*408
    text(d,60,y+20,['01   仅 A 通知 B','02   B 立即转发给 C'][j],31,col)
    text(d,704,y+20,'B–C 纵向净距   %.2f m'%float(r['BC']),29,col)
    text(d,1855,y+20,'C 首次减速   %.2f s'%res[j+1]['C_onset_s'] if i/20>=res[j+1]['C_onset_s'] else 'C 尚未减速',27,'#d4dfed','rm')
    tile=base.copy();g=ImageDraw.Draw(tile)
    for b in back[k,i]:
        car(g,*xy(b['x'],b['y']),b['heading'],b['length'],b['width'],'#889fb2')
    pos={}
    for role,c in zip('ABC',['#fafbff','#76bcff',col]):
        x,Y=pos[role]=xy(r[role+'_x'],r[role+'_y'])
        car(g,x,Y,r[role+'_heading'],r[role+'_length'],r[role+'_width'],c,(k,i,role) in brakes)
        g.rounded_rectangle((x-70,Y+31,x+70,Y+77),9,'#091524')
        text(g,x,Y+54,'%s  %.1f'%(role,float(r[role+'_v'])),24,c,'mm')
    for p in select(ps,k):
        if int(p['send_tick'])==i:
            a,b=p['link'].split('-')
            x0=pos[a][0]+48;x1=pos[b][0]-48;X=x0+(x1-x0)*u
            g.line((x0,163,x1,163),'#eed78d',3)
            g.polygon([(X+13,163),(X-10,152),(X-10,174)],'#ffda50')
    im.paste(tile,(60,y+62))
 msg=next(m for t,m in reversed([(0,'第 4 秒接管三辆西行车，沿原朝向巡航。'),(20,'A 触发模拟急刹。黄色箭头为预警，红灯为制动。'),(21,'B 收到首包，转发组立即向 C 发送。'),(22,'转发组 C 已收到预警，B 尚未制动。'),(26,'两组 B 同时制动，A、B 的运动保持一致。'),(28,'转发组 C 已减速，单跳组 C 刚确认 B 减速。'),(43,'单跳组 C 开始减速，比转发组晚 0.75 秒。'),(82,'转发使 B–C 最小纵向净距增加 8.13 米。')]) if i>=t)
 text(d,60,969,msg,33)
 text(d,60,1036,'SMARTS 干预仿真    /    彩色为受控车辆，灰色为历史交通    /    车速 m/s    /    通信阶段慢放',24,'#a4bed4')
 return im
exe=imageio_ffmpeg.get_ffmpeg_exe()
target=out/'Waymo三车制动.mp4'
with subprocess.Popen([exe,'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','20','-i','-','-c:v','libx264','-preset','veryfast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(target)],stdin=subprocess.PIPE) as p:
 for i in range(101):
    count=60 if i==100 else 8 if 18<=i<46 else 2
    for q in range(count if 20<=i<30 else 1):
        im=draw(i,(q+.5)/count)
        if i==39:im.save(out/'preview.png')
        p.stdin.write(im.tobytes()*(1 if 20<=i<30 else count))
 p.stdin.close();assert p.wait()==0
print(imageio_ffmpeg.count_frames_and_secs(str(target)))
