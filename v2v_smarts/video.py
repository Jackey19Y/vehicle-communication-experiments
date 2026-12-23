"""Side-by-side in time, stacked in space. Run with an archived batch directory."""
import csv, sys, subprocess as sp
from pathlib import Path
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg

out=Path(sys.argv[1])
def read(name):
    with (out/(name+'.csv')).open(encoding='utf-8-sig') as f:
        return [r for r in csv.DictReader(f) if r['trial'] in ('one_42','relay_42')]
keys=['one_42','relay_42']
frames={(r['trial'],int(r['tick'])):r for r in read('trajectories')}
acts={(r['trial'],int(r['tick']),r['role']):float(r['a_mps2']) for r in read('actions')}
packets=read('packets')
trials={r['trial']:r for r in read('trials')}
def tick(k,s):return int(trials[k][s+'_tick'])
advance=(tick(keys[0],'C_onset')-tick(keys[1],'C_onset'))/20
gain=float(trials[keys[1]]['BC_min_m'])-float(trials[keys[0]]['BC_min_m'])
white='#f1f6fc'; dim='#adc0d4'; teal='#50e0c0'; gold='#ffb267'; red='#ff635f'; blue='#74b7ff'
@lru_cache(None)
def font(n):return ImageFont.truetype('/System/Library/Fonts/Hiragino Sans GB.ttc',n)
def txt(x,y,s,n=26,c=white,a='lm',bold=0):
    d.text((x,y),s,font=font(n),fill=c,anchor=a,stroke_width=bold,stroke_fill=c)
def box(x,y,w,h,c,r=10):d.rounded_rectangle((x,y,x+w,y+h),r,c)
def car(x,y,c,on):
    box(x-31,y-13,63,32,'#101927',10)
    box(x-31,y-16,62,32,c,9)
    box(x-21,y-13,38,26,'#182a3b',6)
    box(x-13,y-11,21,22,c,4)
    for s in (-1,1):
        box(x+25,y+s*9-3,5,6,'#fffbd9',2)
        if on:box(x-37,y+s*9-6,12,12,'#b72b43',5)
        box(x-32,y+s*9-4,6,8,'#ff3636' if on else '#842f42',2)
        if on:box(x-31,y+s*9-2,3,4,'#ffe7ce',1)

def draw(t,rate):
    global d
    im=Image.new('RGB',(1920,1080),'#091624');d=ImageDraw.Draw(im)
    i=int(t); f=t-i
    txt(74,64,'三车制动预警   /   转发让尾车提前多久减速？',45,bold=1)
    txt(76,123,'SMARTS  2.0.1    /    实测轨迹回放    /    种子 42    /    车速单位 m/s    /    行驶方向向右',23,dim)
    txt(1845,62,f'{t/20:.3f} s',48,white,'rm',1)
    txt(1845,121,'仿真时间     '+rate,24,teal,'rm')
    for j,k in enumerate(keys):
        y=165+352*j; cy=y+196
        col=[gold,teal][j]
        box(60,y,1800,330,'#11263b',22)
        box(86,y+25,7,36,col,3)
        txt(115,y+42,['01    仅 A 通知 B','02    B 立即转发给 C'][j],31,col,bold=1)
        status='C 等待前车减速'
        if j and i>=tick(k,'C_first_rx'): status='C 收到预警，等待反应'
        if not j and i>=tick(k,'C_confirm'):status='C 确认 B 减速，等待反应'
        if i>=tick(k,'C_command'):status='C 下达制动命令'
        if i>=tick(k,'C_onset'):status=f"C 开始减速于 {tick(k,'C_onset')/20:.2f} s"
        txt(755,y+43,status,27,white)
        def val(s):return (1-f)*float(frames[k,i][s])+f*float(frames[k,min(i+1,140)][s])
        gap=val('BC_gap_m')
        txt(1818,y+42,f'B–C 净距    {gap:.2f} m',31,col,'rm',1)
        box(80,y+84,1760,222,'#26384a',10)
        for off in (-101,101):
            d.line((86,cy+off,1834,cy+off),'#63788c',3)
        for off in (-36,36):
            for q in range(90,1800,100):d.line((q,cy+off,q+48,cy+off),'#697d90',3)
        xs={r:round(172+(val(r+'_x_m')-20)*16.9) for r in 'ABC'}
        left,right=xs['C']+31,xs['B']-31
        yy=cy-57
        d.line((left,yy,right,yy),col,3)
        for q in [left,right]:d.line((q,yy-7,q,yy+7),col,3)
        txt((left+right)//2,yy-21,f'{gap:.2f} m',21,col,'mm')
        for r,c in zip('ABC',[white,blue,col]):
            x=xs[r];v=val(r+'_v_mps')
            car(x,cy,c,acts.get((k,i,r),0)<0)
            txt(x,cy+67,f'{r}  {v:.1f}',23,c,'mm',1)
        for p in packets:
            if p['trial']!=k:continue
            lo,hi=int(p['send_tick']),int(p['received_tick'])
            if lo<=t<hi:
                a,b=p['link'].split('-')
                x0,x1=xs[a]-39,xs[b]+39
                u=(t-lo)/(hi-lo);x=x0+(x1-x0)*u
                d.line((x0,cy,x1,cy),'#93dbfa',3)
                d.polygon([(x-11,cy),(x+7,cy-9),(x+7,cy+9)],'#ffdf72')
    events=[(0,'三车同速巡航，初始净距均为 18 米。C 只能观察 B。'),
            (20,'A 紧急制动并发出预警。黄色箭头表示预警传输。'),
            (21,'B 收到首包。下方的 B 立即转发，无需等自己制动。'),
            (22,'下方 C 已收到预警。此时两组 B 都还在巡航。'),
            (26,'两组 B 同时下达制动命令。'),
            (27,'转发组 C 下达制动命令。'),
            (28,'转发组 C 已开始减速，单跳组 C 刚确认 B 减速。'),
            (42,'单跳组 C 下达制动命令。'),
            (43,f'单跳组 C 开始减速，比转发组晚 {advance:.2f} 秒。'),
            (104,f'三车停稳。转发使 C 提前 {advance:.2f} 秒减速，最小净距增加 {gain:.2f} 米。')]
    txt(76,920,next(s for a,s in reversed(events) if i>=a),35,white,bold=1)
    txt(76,988,'A  头车      B  中间车      C  尾车       /       红灯表示正在制动       /       数据间隔 50 ms，帧间线性插值',24,dim)
    box(76,1032,1768,7,'#30495f',3)
    if t:box(76,1032,1768*t/140,7,teal,3)
    return im

exe=imageio_ffmpeg.get_ffmpeg_exe()
target=out/'三车制动对照.mp4'
cmd=[exe,'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','20','-i','-','-c:v','libx264','-preset','veryfast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(target)]
with sp.Popen(cmd,stdin=sp.PIPE) as proc:
    for a,b,step,rate in [(0,18,2,'0.5×'),(18,48,8,'0.125×'),(48,140,2,'0.5×'),(140,141,60,'结束')]:
        for n in range((b-a)*step):
            t=min(140,a+n/step)
            frame=draw(t,rate)
            if t==21.5:frame.save(out/'视频预览.png')
            proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    assert proc.wait()==0
sp.run([exe,'-hide_banner','-i',str(target),'-f','null','-'],check=True)
