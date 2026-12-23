"""Plot shifts in the predicted target endpoint with fixed SMART proposals."""
import csv
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

from turn_counterfactual import DEST

font = FontProperties(fname="/System/Library/Fonts/Hiragino Sans GB.ttc",size=12)
rows=list(csv.DictReader((DEST/"cases.csv").open()))
fig,axes=plt.subplots(1,2,figsize=(11.8,4.5),layout="constrained")
for ax in axes:
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(True,axis="y",alpha=.18)
    ax.set_ylim(0,103)
    ax.set_ylabel("累计样本占比 (%)",fontproperties=font)
    ax.set_xlabel("三秒终点偏移 (m)",fontproperties=font)
    ax.set_xscale("symlog",linthresh=.01)
    ticks=[0,.01,.03,.1,.3,1,3,10]
    ax.set_xticks(ticks,[str(v) for v in ticks])
    ax.set_xlim(0,12)


def curve(ax,values,label,color):
    vals=np.sort(values)
    ax.step(np.r_[0,vals,12],np.r_[0,100*np.arange(1,len(vals)+1)/len(vals),100],
            where="post",color=color,label=label,lw=2)


for k,title,c in zip(("none_vs_left","none_vs_right","left_vs_right"),
                     ("无灯与左灯","无灯与右灯","左灯与右灯"),
                     ("#0367ad","#11846e","#c64832")):
    sub=[float(r["end_shift_m"]) for r in rows if r["pair"]==k]
    curve(axes[0],sub,title,c)
    if k=="left_vs_right":
        curve(axes[1],sub,"概率加权终点",c)
        print("Largest 15 share of total",sum(sorted(sub)[-15:])/sum(sub))
        print("Remaining mean",np.mean(sorted(sub)[:-15]))
top=[float(r["top_end_m"]) for r in rows if r["pair"]=="left_vs_right"]
curve(axes[1],top,"首选轨迹终点","#34558b")
axes[1].set_xlim(0,max(12,max(top)*1.05))
axes[0].set_title("不同信号下的概率加权终点",fontproperties=font)
axes[1].set_title("切换左右灯时，首选轨迹与加权终点的差异",fontproperties=font)
for ax in axes:
    ax.legend(loc="lower right",prop=font,frameon=False)
fig.savefig(DEST/"shifts.png",dpi=135)
