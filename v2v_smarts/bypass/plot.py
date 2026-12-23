"""Compare actual speed and lane displacement. Stop each curve at first contact."""
import os
from check import frames,roles,cases,out
os.environ.setdefault('MPLCONFIGDIR',str(out.resolve().parents[1]/'.work'/'mpl-bypass'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
font=FontProperties(fname='/System/Library/Fonts/Hiragino Sans GB.ttc')
fig,axes=plt.subplots(2,3,figsize=(15,8),sharex=True,sharey='row')
fig.subplots_adjust(left=.072,right=.978,bottom=.16,top=.79,wspace=.09,hspace=.17)
labels=['无急刹','追尾 · 直接跟踪','追尾 · 仅提示左侧路线','追尾 · 加让行和转向辅助']
palette=['#728399','#ce4327','#865bac','#008878']
for j,k in enumerate(roles):
    axes[0,j].set_title(k+['    中间车道前车','    中间车道后车','    右侧车道'][j],fontproperties=font,fontsize=15,pad=12)
    for ax in axes[:,j]:
        ax.set_xlim(.1,9.05)
        ax.set_xticks([1,2,3,4,5,6,7,8,9])
        ax.grid(axis='y',color='#e0e7ee')
        ax.axvline(3.05,color='#6e8091',ls=':',lw=1.4)
        ax.tick_params(length=0,pad=7,colors='#3b5061')
        for edge in ax.spines.values():edge.set_visible(False)
    axes[1,j].axhline(1.65,color='#8c97a4',ls='--',lw=1)
    axes[1,j].set_xlabel('场景时间（秒）',fontproperties=font,labelpad=8,fontsize=12)
axes[0,0].set_ylabel('速度（m/s）',fontproperties=font,fontsize=13)
axes[1,0].set_ylabel('相对起始车道左移（米）',fontproperties=font,fontsize=13)
axes[0,0].set_ylim(0,13)
axes[1,0].set_ylim(-1,4)
for z,c in enumerate(cases):
    f=frames(c)
    for j,k in enumerate(roles):
        rr=[]
        for t in range(179):
            rr.append(f[t,k])
            if rr[-1]['contacts']:break
        for ax,m in zip(axes[:,j],['v','lateral']):
            x=[float(r['clock']) for r in rr]
            y=[float(r[m]) for r in rr]
            ax.plot(x,y,color=palette[z],lw=2.3,label=labels[z],ls=['--','-','--','-'][z])
            if rr[-1]['contacts']:ax.plot(x[-1],y[-1],marker='X',ms=10,color=palette[z],mec='white',mew=.8)
fig.text(.055,.934,'三辆车在四种工况下的速度和横向位移',fontproperties=font,fontsize=22,color='#142c40')
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper left',bbox_to_anchor=(.047,.915),ncol=4,frameon=False,prop=FontProperties(fname=font.get_file(),size=13))
fig.text(.06,.04,'竖点线标出 3.05 秒的脚本追尾。横虚线表示向左偏移 1.65 米。叉号标记首次接触，曲线在此截断，避免将碰后强制停车误读为主动刹车。',fontproperties=font,fontsize=12,color='#435d70')
fig.savefig(out/'responses.png',dpi=150)
