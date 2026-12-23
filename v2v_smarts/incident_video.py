import csv,sys,subprocess,imageio_ffmpeg
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
out=Path(sys.argv[1])
def read(n):
 with (out/(n+'.csv')).open() as h:return [r for r in csv.DictReader(h) if r['gap']=='12']
frames={(r['case'],int(r['tick'])):r for r in read('frames')}
brake={(r['case'],int(r['tick']),r['role']) for r in read('actions') if float(r['value'])<0}
packets=read('packets')
@lru_cache(None)
def font(n):return ImageFont.truetype('/System/Library/Fonts/Hiragino Sans GB.ttc',n)
def text(x,y,s,n=26,c='#f4f7fc',anchor='lm'):d.text((x,y),s,font=font(n),fill=c,anchor=anchor)
def box(x,y,w,h,c,r=7):d.rounded_rectangle((x,y,x+w,y+h),r,c)
red='#ff796a';mint='#51e0c1';grey='#aabfd2';yellow='#ffd06a'
def render(i,phase):
 global d
 im=Image.new('RGB',(1920,1080),'#081625');d=ImageDraw.Draw(im)
 text(62,52,'中间车道发生事故，尾车能避免追尾吗？',42)
 text(1856,53,f'仿真时间   {i*.05:.2f} s',33,mint,'rm')
 text(64,110,'SMARTS   /   三车道直路    ·    初始 B–C 净距 12 米    ·    A、B、C 初速 18 m/s    ·    向右行驶',25,grey)
 for j,k in enumerate(['off','one','relay']):
    r=frames[k,i];y=295+266*j
    box(54,y-141,1812,252,'#10273b',16)
    text(83,y-105,['01   无通信','02   仅 A 通知 B','03   B 立即转发给 C'][j],29)
    hit='BC' in r['contacts']
    text(837,y-105,'二次追尾' if hit else ('C 已停稳' if float(r['C_v'])==0 else 'C 行驶中'),26,red if hit else mint)
    text(1834,y-105,'C 速度  %.1f m/s      B–C 净距  %.2f m'%(float(r['C_v']),max(0,float(r['BC']))),26,red if hit else grey,'rm')
    box(72,y-72,1776,156,'#273a4d')
    for z in [-20,32]:
        for x in range(84,1810,90):d.line((x,y+z,x+44,y+z),'#77899a',2)
    for z in [-67,79]:d.line((80,y+z,1840,y+z),'#8297ac',2)
    xs={a:round(124+float(r[a+'_x'])*10.25) for a in 'ABCDELR'}
    for pair in r['contacts'].split():
        l,h=sorted(xs[a] for a in pair)
        d.rounded_rectangle((l-24,y-12,h+24,y+24),10,'#7a3334',red,3)
    for a,c in zip('ABCDELR',['#fafcff','#79bdff',mint,'#ff9869','#ffbd81',grey,grey]):
        x=xs[a];z=y+6+dict(L=-52,R=52).get(a,0)
        box(x-19,z-8,38,16,c,5)
        box(x-11,z-6,22,12,'#152535',3)
        box(x-6,z-5,11,10,c,2)
        if (k,i,a) in brake:box(x-22,z-8,5,16,'#ff3232',2)
        if a in 'ABCDE':
            text(x,z+38 if a!='B' else z-39,a,22,c,'mm')
    for p in packets:
        if p['case']==k and int(p['send_tick'])==i:
            a,b=p['link'].split('-');l=xs[b]+27;h=xs[a]-27;x=h+(l-h)*phase
            d.line((l,y+6,h,y+6),yellow,3);d.polygon([(x-8,y+6),(x+7,y-2),(x+7,y+14)],yellow)
 msg=next(m for t,m in reversed([(0,'D 静止在中间车道，E 正向它驶近。两侧灰色车辆正常通行。'),(20,'E 追尾 D，中间车道受阻。'),(21,'A 观察到 E 停车，开始制动。黄色箭头表示预警。'),(23,'转发组 C 收到预警，此时 B 尚未制动。'),(29,'转发组 C 已经减速，比单跳组提前 0.75 秒。'),(86,'单跳组 C 追尾 B。'),(96,'无通信组也发生追尾。转发组 B、C 停稳后相距 11.10 米。')]) if t<=i)
 text(66,986,msg,32)
 text(66,1042,'红框表示 SMARTS 检测到接触    /    碰撞后按规则停车    /    仅展示 12 米工况',22,grey)
 return im
exe=imageio_ffmpeg.get_ffmpeg_exe();dst=out/'中间车道事故.mp4'
with subprocess.Popen([exe,'-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','20','-i','-','-c:v','libx264','-crf','15','-pix_fmt','yuv420p','-movflags','+faststart',str(dst)],stdin=subprocess.PIPE) as p:
 for i in range(141):
    count=45 if i==140 else 7 if 18<=i<=31 else 4 if 84<=i<=98 else 2
    for j in range(count if 21<=i<=30 else 1):
        im=render(i,(j+.5)/count)
        if i==109:im.save(out/'preview.png')
        p.stdin.write(im.tobytes()*(1 if 21<=i<=30 else count))
 p.stdin.close();assert p.wait()==0
print(imageio_ffmpeg.count_frames_and_secs(str(dst)))
