"""Plot saved open-loop proposals in westbound coordinates; no traffic used in selection."""
import numpy as np,os
from audit_results import out,read,world,snap,pool,box
os.environ.setdefault('MPLCONFIGDIR',str(out.resolve().parents[1]/'.work'/'mpl-bypass'))
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
font=FontProperties(fname='/System/Library/Fonts/Hiragino Sans GB.ttc')
fig,axes=plt.subplots(2,1,figsize=(13,7))
fig.subplots_adjust(top=.82,bottom=.15,left=.09,right=.97,hspace=.5)
fig.text(.055,.925,'F1 的 16 条候选轨迹为什么没能绕行？',fontproperties=font,fontsize=20)
fig.text(.055,.868,'修正类别和历史输入后，在 5.10 秒的现场采样。横轴沿行车方向，向上为驾驶员左侧。',fontproperties=font,fontsize=12)
own,nb=snap['100'][-1]
def line(p):return [(own[0]-a.centroid.x,own[1]-a.centroid.y) for a in p]
def draw(ax,p,c,title):
    x,y=p.exterior.xy
    ax.fill(own[0]-np.array(x),own[1]-np.array(y),facecolor=c,alpha=.68,edgecolor=c)
    ax.text(own[0]-p.centroid.x,own[1]-p.centroid.y,title,ha='center',va='center',color='#112c37',fontsize=10)
frames=read('crash_frames')
f3=[box(*[float(r[k]) for k in ('x','y','h')]) for r in frames if r['role']=='F3' and 100<=int(r['tick'])<=152]
for i,ax in enumerate(axes):
    ax.set_xlim(-2,34);ax.set_ylim(-5,4)
    ax.set_ylabel('横向距离（米）',fontproperties=font)
    ax.grid(alpha=.13);ax.set_axisbelow(True)
    for key in 'DE':draw(ax,box(*nb[key][:3]),'#f79967',key)
    for j,p in enumerate(pool['100_fixed']):
        if i and j!=11:continue
        polys=world(p,own)
        ax.plot(*zip(*line(polys)),color='#008276' if j==11 else '#b64540',lw=2 if j==11 else 1.2,alpha=1 if j==11 else .6)
        if i:
            draw(ax,polys[25],'#32b89f','F1')
            ax.plot(*zip(*line(f3)),ls='--',color='#305fad')
            draw(ax,f3[-1],'#74a6ff','F3')
    ax.set_title(['15 条与事故车重叠（红），1 条从右侧擦过（绿）','7.70 秒叠加基线中的 F3（蓝），右绕候选与 F3 车身重叠'][i],fontproperties=font,fontsize=13,loc='left')
axes[1].set_xlabel('相对 F1 初始位置的西向距离（米）',fontproperties=font)
fig.text(.06,.032,'这是离线轨迹检查。F3 采用原基线的实测位置，未对这条假设路线做出响应。图中车身按坐标轴比例绘制。',fontproperties=font,fontsize=11)
fig.savefig(out/'diagnosis.png',dpi=140)
