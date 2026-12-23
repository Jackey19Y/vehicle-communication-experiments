"""Plot F1's signed right displacement over time for each matched trial."""
from no_f3_check import out,base,seeds,frames,stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
import numpy as np
font=FontProperties(fname='/System/Library/Fonts/Hiragino Sans GB.ttc')
ink='#112940';muted='#486177'
colors=['#0c7c69','#4456ce','#cf5505','#a33579','#1b91c0']
fig,axes=plt.subplots(2,2,figsize=(15,8.5),sharex=True,sharey=True)
fig.subplots_adjust(left=.075,right=.967,wspace=.09,hspace=.38,top=.805,bottom=.145)
def put(x,y,s,size,col=ink):
    fig.text(x,y,s,fontproperties=font,fontsize=size,color=col)
put(.054,.923,'移除 F3 后，F1 向右移动了多远？',25)
put(.055,.868,'纵轴为 F1 相对中间车道中心线的右偏距离（米），横轴为场景时间（秒）',14,muted)
put(.668,.929,'采样种子',13,muted)
handles=[Line2D([0],[0],color=c,lw=3,label=str(s)) for c,s in zip(colors,seeds)]
fig.legend(handles=handles,loc='upper right',bbox_to_anchor=(.98,.918),ncol=5,frameon=False,fontsize=12,handlelength=1.6,columnspacing=1)
for i,(group,mode) in enumerate([('B   最近点排序','direct'),('C   中点排序','midpoint')]):
    for j,folder in enumerate((base,out)):
        ax=axes[i,j];ax.set_axisbelow(True)
        ax.grid(axis='y',color='#dae4ed',lw=.9)
        ax.axvline(3.05,c='#8999a9',lw=1,ls=':')
        ax.axhline(1.65,c='#6a7d8f',lw=1.3,ls='--')
        ax.text(.38,1.83,'1.65 m',color=muted,fontsize=11)
        ax.text(3.15,3.3,'追尾',fontproperties=font,color=muted,fontsize=10)
        n=0
        for color,seed in zip(colors,seeds):
            fs=frames(folder,mode+('' if seed==42 else '_'+str(seed)))
            z=stats(fs,'F1')
            n+=bool(z['clear_s']) and not z['contact'] and not z['offroad_frames']
            y=[-float(fs[t,'F1']['lateral']) for t in range(179)]
            ax.plot(np.arange(179)*.05+.1,y,color=color,lw=2.25 if seed==42 else 1.8,alpha=.93)
            ax.plot(9,y[-1],'o',c=color,ms=5)
        ax.set_title(group+'    /    '+('保留 F3' if not j else '移除 F3'),fontproperties=font,fontsize=15,loc='left',color=ink,pad=10)
        ax.set_title(f'完全通过    {n} / 5',fontproperties=font,fontsize=14,loc='right',color='#0c7c69' if n else muted,pad=10)
        ax.set(xlim=(0,9.15),ylim=(-.65,4.05),xticks=range(10),yticks=range(5))
        ax.tick_params(axis='both',length=0,pad=6,colors=muted,labelsize=11,labelbottom=True)
        for spine in ax.spines.values():spine.set_visible(False)
put(.055,.04,'虚线为统一的右移判定阈值。完全通过还要求 F1 车尾越过两辆事故车的最前端，全程无接触且未驶出道路。',13,muted)
fig.savefig(out/'F3_displacement.png',dpi=170)
fig.savefig(out/'F3_displacement.pdf')
fig.savefig(out/'plot_review.png',dpi=68)
