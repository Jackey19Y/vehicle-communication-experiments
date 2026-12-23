from pathlib import Path
from collections import Counter
from smarts.waymo.waymo_open_dataset.protos.scenario_pb2 import Scenario
import math
root=Path(__file__).resolve().parent
raw=(root/'motion_data_one_scenario.tfrecord').read_bytes()
assert len(raw)==952963 and int.from_bytes(raw[:8],'little')==len(raw)-16
s=Scenario.FromString(raw[12:-4])
ego=s.tracks[s.sdc_track_index]
print(s.scenario_id,len(s.timestamps_seconds),s.timestamps_seconds[-1]-s.timestamps_seconds[0],Counter(t.object_type for t in s.tracks),Counter(f.WhichOneof('feature_data') for f in s.map_features),ego.id)
import csv,subprocess,imageio_ffmpeg
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
ids=[1645,1670,1678]
colors=['#ffd07b','#52dfce','#80b9ff']
cars=[next(t for t in s.tracks if t.id==k) for k in ids]
def speed(a):return math.hypot(a.velocity_x,a.velocity_y)
with (root/'tracks.csv').open('w',newline='') as h:
 w=csv.writer(h);w.writerow(['frame','time_s','id','x','y','heading','speed_mps','length','width'])
 for i,time in enumerate(s.timestamps_seconds):
  for t in s.tracks:
   a=t.states[i]
   if a.valid:w.writerow([i,time-s.timestamps_seconds[0],t.id,a.center_x,a.center_y,a.heading,speed(a),a.length,a.width])
for t in cars:
 v=[speed(a) for a in t.states]
 print(t.id,min(v),max(v),min(v[i+10]-v[i] for i in range(81)))
print('max lateral offsets',*[max(abs(x.center_y-y.center_y) for x,y in zip(a.states,b.states)) for a,b in zip(cars,cars[1:])])
def xy(x,y):return (760+(x+7785)*9.4,530-(y+6693)*9.4)
@lru_cache(None)
def font(n):return ImageFont.truetype('/System/Library/Fonts/Hiragino Sans GB.ttc',n)
def txt(x,y,v,n=24,c='#eff6ff'):
 d.text((x,y),v,font=font(n),fill=c,anchor='lm')
base=Image.new('RGB',(1920,1080),'#0c1927')
d=ImageDraw.Draw(base)
for tag,c,width in [('lane','#21394d',31),('lane','#385067',1),('road_line','#637889',2),('road_edge','#94a7b4',3),('crosswalk','#527489',1)]:
 for m in s.map_features:
  if not m.HasField(tag):continue
  g=getattr(m,tag)
  pts=[xy(p.x,p.y) for p in (g.polygon if tag=='crosswalk' else g.polyline)]
  if len(pts)>1:d.line(pts+([pts[0]] if tag=='crosswalk' else []),c,width)
exe=imageio_ffmpeg.get_ffmpeg_exe()
target=root/'Waymo路口回放.mp4'
with subprocess.Popen([exe,'-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','10','-i','-','-c:v','libx264','-crf','15','-pix_fmt','yuv420p','-movflags','+faststart',str(target)],stdin=subprocess.PIPE) as p:
 for i,time in enumerate(s.timestamps_seconds):
  im=base.copy();d=ImageDraw.Draw(im)
  for t in sorted(s.tracks,key=lambda a:a.id in ids):
   a=t.states[i]
   if not a.valid:continue
   x,y=xy(a.center_x,a.center_y)
   u,v=math.cos(a.heading),-math.sin(a.heading)
   def pos(l,w):return (x+9.4*(u*l-v*w),y+9.4*(v*l+u*w))
   c=colors[ids.index(t.id)] if t.id in ids else ('#ff81a3' if t.object_type==2 else '#b7c4d1')
   l,w=a.length/2,a.width/2
   d.polygon([pos(l,w),pos(-l,w),pos(-l,-w),pos(l,-w)],c,outline='#0d1822')
   if t.object_type==1:d.line([pos(.48*l,.72*w),pos(.48*l,-.72*w)],'#24394c',4)
   if t.id in ids:
    d.line((x,y+14,x,y+37),c,2);txt(x-29,y+55,str(t.id),23,c)
  d.rectangle((0,0,1920,104),'#08121f');d.rectangle((1520,0,1920,1080),'#102337')
  txt(42,52,'Waymo   /   城市路口轨迹回放',37)
  txt(880,54,'西行车辆     ←     行驶方向',25,'#b5cfe5')
  txt(1315,54,f'{time-s.timestamps_seconds[0]:05.2f} s',34)
  txt(1555,60,'WOMD    /    01',30,'#52dfce')
  txt(1555,133,'三辆西行车辆',34)
  txt(1555,193,'轨迹编号  ·  速度（m/s）',23,'#aec4d7')
  for j,t in enumerate(cars):
   y=276+j*178
   txt(1555,y,str(t.id),32,colors[j]);txt(1750,y,f'{speed(t.states[i]):.2f}',37)
   d.line((1555,y+100,1870,y+100),'#416078',2)
   if i:d.line([(1555+k*3.5,y+100-speed(t.states[k])*6) for k in range(i+1)],colors[j],4)
  txt(1555,823,'原始观测  /  10 Hz',26)
  txt(1555,880,'未加入制动或通信干预',23,'#aec4d7')
  txt(1555,963,'SCENARIO ID',19,'#87a0b8');txt(1555,1011,s.scenario_id,25)
  if i==40:im.save(root/'preview.png')
  p.stdin.write(im.tobytes())
 p.stdin.close();assert p.wait()==0
print(imageio_ffmpeg.count_frames_and_secs(str(target)))
