"""Plot the actual F1 route samples at the first planning step, using the westbound replay view."""
import csv, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Polygon, Circle, Rectangle
from smarts.waymo.waymo_open_dataset.protos.scenario_pb2 import Scenario

root=Path(__file__).resolve().parents[2]
q=root/'results_bypass/direct_20261221_161810'
record=root/'v2v_smarts/waymo/motion_data_one_scenario.tfrecord'
scenario=Scenario.FromString(record.read_bytes()[12:-4])
def rows(kind):
    with (q/f'midpoint_{kind}.csv').open() as f:
        return [r for r in csv.DictReader(f) if r['tick']=='40']
cars={r['role']:r for r in rows('frames')}
F=cars['F1']
h=float(F['h'])
rot=np.array([[math.cos(h),-math.sin(h)],[math.sin(h),math.cos(h)]])
origin=np.array([float(F['x']),float(F['y'])])-1.5*rot[:,0]
C=np.load(q/'midpoint_inputs.npz')['40_routes'][0]
B=np.load(q/'direct_inputs.npz')['40_routes'][0]
assert np.array_equal(C[[3,8]],B[[4,3]])
navy='#0a1524'; bright='#f0f6ff'; muted='#adc2d6'; blue='#56cfff'; gold='#ffca59'; mint='#60e9bc'
fig=plt.figure(figsize=(19.2,10.8),dpi=100,facecolor=navy)
ax=fig.add_axes((0,0,1,1),xlim=(0,1920),ylim=(1080,0))
ax.axis('off')
font=FontProperties(fname='/System/Library/Fonts/Hiragino Sans GB.ttc')
def txt(x,y,s,size=27,c=bright,align='left',bold=False):
    t=ax.text(x,y,s,ha=align,va='center',fontsize=size*.72,fontproperties=font,color=c,zorder=20)
    if bold:
        import matplotlib.patheffects as pe
        t.set_path_effects([pe.withStroke(linewidth=.8, foreground=c)])
def line(p,col,w=2,z=4,**kw):
    clip=kw.pop('clip_path',None)
    artist,=ax.plot(*np.array(p).T,color=col,lw=w*.72,zorder=z,solid_capstyle='round',**kw)
    if clip is not None:artist.set_clip_path(clip)
def dot(x,y,r,col,edge='none',lw=1,z=10):
    ax.add_patch(Circle((x,y),r,facecolor=col,edgecolor=edge,lw=lw*.72,zorder=z))
def xy(p):
    return (np.array(p)-origin)*[12.75,-12.75]+[1440,342]
panel=Rectangle((64,236),1792,229,facecolor='#142737',lw=0,zorder=1)
ax.add_patch(panel)
for tag,col,w in [('lane','#263f52',46),('lane','#405b6d',1.3),('road_line','#708594',1.9),('road_edge','#8199a8',2.5)]:
    for feat in scenario.map_features:
        if feat.HasField(tag):
            p=np.array([(v.x,v.y) for v in getattr(feat,tag).polyline])
            if len(p)<2:continue
            p=xy(p)
            if p[:,0].min()>1880 or p[:,0].max()<40 or p[:,1].max()<210 or p[:,1].min()>490:continue
            line(p,col,w,2,clip_path=panel)
def vehicle(r,role=''):
    center=xy([float(r['x']),float(r['y'])])
    h=float(r['h'])
    a=np.array([np.cos(h),-np.sin(h)])*float(r.get('l',3.68))*6.375
    b=np.array([np.sin(h),np.cos(h)])*float(r.get('w',1.47))*6.375
    col={'F1':mint,'F2':'#ffe2a0','F3':'#92baff','D':'#ffab94','E':'#ff8c79'}.get(role,'#638094')
    car=Polygon([center+i*a+j*b for i,j in [(1,1),(-1,1),(-1,-1),(1,-1)]],fc=col,ec=navy,lw=1,zorder=6,clip_path=panel)
    ax.add_patch(car)
    car.set_clip_path(panel)
    if role:txt(*center,role,16,navy,'center',True)
for r in rows('background'):vehicle(r)
for role,r in cars.items():vehicle(r,role)
txt(64,63,'C 组怎样确定车道段的中点？',48,bright,bold=True)
txt(1856,60,'Waymo    /    Flow-Planner × SMARTS    /    2.10 s',27,muted,'right')
line([(64,119),(1856,119)],'#34495c',2)
txt(68,185,'←   F1 向左行驶，右侧车道在图上方',25,muted)
for index,color,label,ty in [(3,blue,'右侧短段',185),(8,gold,'当前车道长段',522)]:
    local=C[index,:,:2]
    pts=xy(local@rot.T+origin)
    dist=np.linalg.norm(local[10])
    print(label, dist,pts[[0,10,19]])
    line(pts,navy,9,4)
    line(pts,color,5,5)
    for x,y in pts[[0,19]]:
        line([(x,y-11),(x,y+11)],navy,8,7)
        line([(x,y-10),(x,y+10)],color,4,8)
    for x,y in pts[1:-1]:
        dot(x,y,2.6,color,z=5)
    x,y=pts[10]
    line([(x,y),(x,ty+np.sign(y-ty)*27)],navy,6,7)
    line([(x,y),(x,ty+np.sign(y-ty)*27)],color,2.6,8)
    dot(x,y,17,navy,color,3)
    dot(x,y,8,color)
    txt(x,ty,f'{label}中点   ·   距 F1 后轴 {dist:.2f} 米',30,color,'center',True)
dot(1440,342,5,navy,mint,2)
line([(1440,350),(1440,488)],mint,2,9)
txt(1440,522,'F1 后轴  ·  测距原点',27,mint,'center')
txt(1856,185,'短竖线表示车道段的起点和终点',23,muted,'right')
line([(64,583),(1856,583)],'#34495c',2)
txt(64,648,'放大看 20 个采样点',35,bright,bold=True)
txt(1856,648,'沿行驶方向从右往左数，代码取第 11 个点（索引 10）',26,muted,'right')
xx=np.linspace(1777,143,20)
yy=805
line([(143,yy),(1777,yy)],'#5e788f',4)
for i,x in enumerate(xx):
    dot(x,yy,7,'#a7bfd4')
    txt(x,yy+44,str(i+1),22,mint if i==10 else muted,'center')
dot(xx[10],yy,17,navy,mint,3)
dot(xx[10],yy,8,mint)
line([(xx[10],yy-18),(xx[10],743),(xx[10]-34,743)],mint,2)
txt(xx[10]-49,743,'C 组取第 11 点',29,mint,'right',True)
line([(960,yy-17),(960,yy+17)],bright,3)
line([(960,yy+17),(960,887),(1014,887)],bright,2)
txt(1030,887,'几何中点在第 10 和第 11 点之间',25,bright)
txt(143,749,'终点',22,muted,'center')
txt(1777,749,'起点',22,muted,'center')
ax.add_patch(Rectangle((64,929),1792,100,facecolor='#142b3e',lw=0))
txt(100,977,'两段起点离 F1 都约 25 米。右侧车道段更短，中点更近，所以在 C 组排第 4，当前车道长段排第 9。',29,bright)
fig.savefig(q/'F1_midpoints.png',dpi=175)
fig.savefig(q/'F1_midpoints.pdf')
fig.savefig(q/'F1_midpoints_preview.png',dpi=60)

