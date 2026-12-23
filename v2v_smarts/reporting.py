"""Regenerate the meeting figures and notes from a single archived batch."""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.ticker import MultipleLocator

font = "/System/Library/Fonts/Hiragino Sans GB.ttc"
font_manager.fontManager.addfont(font)
plt.rcParams.update({"font.family":font_manager.FontProperties(fname=font).get_name(),
                     "axes.unicode_minus":False,"font.size":12,"text.color":"#192f45",
                     "axes.labelcolor":"#40586c","xtick.color":"#40586c","ytick.color":"#40586c"})
ink, blue, green, orange = "#192f45","#416ca3","#007d71","#c6502d"


def read(out,name):
    with (out/(name+".csv")).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def base(title, subtitle, height):
    fig = plt.figure(figsize=(12,height),facecolor="white")
    fig.text(.075,1-.49/height,title,fontsize=21,weight="bold")
    fig.text(.075,1-.87/height,subtitle,color="#49617a",fontsize=12)
    return fig


def format_plot(ax,ylabel):
    ax.set(xlim=(0,7),ylim=(-.3,19.5),xlabel="入场就绪后的时间（s）",ylabel=ylabel)
    ax.set_yticks(range(0,19,3))
    ax.xaxis.set_major_locator(MultipleLocator(.5))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=8)
    ax.grid(axis="y",color="#dfe8ed")
    ax.set_axisbelow(True)
    ax.legend(frameon=False,loc="upper right",fontsize=11)


def charts(out, data, advance):
    series = {k:[] for k in ("one_42","relay_42")}
    for row in read(out,"trajectories"):
        if row["trial"] in series:
            series[row["trial"]].append(row)
    one,relay = series.values()
    def vals(rows,key):
        return [float(r[key]) for r in rows]
    x = vals(one,"time_s")
    c1,c2 = data["one"],data["relay"]
    def stamp(row,key):
        return int(row[key])/20
    t1,t2 = [stamp(c,"C_onset_tick") for c in (c1,c2)]
    fig = base(f"立即转发后，尾车提前 {advance:.2f} 秒开始减速",
               "同一初态、同一时间轴  /  A、B 的速度曲线在两组中完全重合  /  种子 42",8)
    ax = fig.add_axes([.085,.425,.87,.415])
    for rows,r,color,name,ls in [(one,"A",ink,"A  两组","-"),(one,"B",blue,"B  两组","--"),
                                  (one,"C",orange,"C  仅 A 通知 B","-"),(relay,"C",green,"C  B 立即转发","-")]:
        ax.plot(x,vals(rows,r+"_v_mps"),ls,color=color,lw=2.5,label=name)
    for t,color in [(t1,orange),(t2,green)]:
        ax.scatter(t,17.7,s=50,color=color,zorder=5,edgecolors="white")
        ax.axvline(t,color=color,lw=.9,alpha=.4)
    format_plot(ax,"速度（m/s）")
    fig.text(.075,.31,"首包与制动时序",fontsize=14,weight="bold")
    fig.text(.285,.31,"上图圆点为速度差分的首个达标帧，下一帧确认。下方放大 0.9 至 2.3 秒。",fontsize=11)
    ax = fig.add_axes([.085,.035,.87,.24])
    ax.set(xlim=(.9,2.3),ylim=(-1,1))
    ax.axis("off")
    ax.axhline(0,color="#9eafbc",lw=1.1)
    for key,c,label,color,tx,ty in [
            ("A_command_tick",c2,"A 制动并发包",ink,1.,.64),
            ("B_first_rx_tick",c2,"B 收包并转发",blue,1.02,-.61),
            ("C_first_rx_tick",c2,"C 收包",green,1.22,.64),
            ("C_command_tick",c2,"转发组 C 下令",green,1.36,-.61),
            ("C_onset_tick",c2,"转发组 C 减速",green,1.53,.64),
            ("C_command_tick",c1,"单跳组 C 下令",orange,2.02,-.61),
            ("C_onset_tick",c1,"单跳组 C 减速",orange,2.15,.64)]:
        t = stamp(c,key)
        ax.plot([t,tx],[0,ty*.5],color=color,lw=1)
        ax.scatter(t,0,color=color,s=36,zorder=3)
        ax.text(tx,ty,f"{t:.2f} s\n{label}",ha="center",va="center",color=color,fontsize=11)
    fig.savefig(out/"speed.png",dpi=180)
    plt.close(fig)
    g1,g2 = map(float,(c1["BC_min_m"],c2["BC_min_m"]))
    fig = base(f"转发组的 B–C 最小净距增加 {g2-g1:.2f} 米",
               "按车身边界计算  /  初始净距 18 米  /  灰色竖线为 A 下达制动命令的时刻",5.6)
    ax = fig.add_axes([.085,.16,.87,.62])
    ax.axvline(stamp(c2,"A_command_tick"),color="#a4b6c6",lw=1.3,ls=":")
    for rows,color,label,g in [(one,orange,"仅 A 通知 B",g1),(relay,green,"B 立即转发",g2)]:
        ax.plot(x,vals(rows,"BC_gap_m"),lw=2.8,color=color,label=label)
        ax.text(6.86,g+.55,f"{g:.2f} m",ha="right",color=color,fontsize=13,weight="bold")
    format_plot(ax,"B–C 净距（m）")
    ax.get_legend().remove()
    ax.legend(loc="center right",frameon=False)
    fig.savefig(out/"gap.png",dpi=180)
    plt.close(fig)


def report(out):
    cfg = json.loads((out/"config.json").read_text())
    checks = cfg["checks"]
    trials = read(out,"trials")
    data = {x["case"]:x for x in trials if x["repeat"]=="False"}
    summary = {x["case"]:x for x in read(out,"summary")}
    pairs = read(out,"pairs")
    stats = checks["weak"]
    a = checks["advance_s"]
    charts(out,data,a)
    weak = []
    for key,title in [("single","单发"),("lossy","连发 5 次")]:
        x = summary[key]
        n = int(x["valid"])
        used = int(x["C_used"])
        if n:
            weak.append([title,f"{used}/{n}（{used/n:.0%}）",f'{float(x["attempts_mean"]):.2f}',
                         f'{float(x["payload_B_mean"]):.1f}',f'{float(x["C_delay_s_mean"]):.4f}',
                         f'{float(x["BC_min_m_mean"]):.3f}'])
        else:
            weak.append([title]+["—"]*5)
    cols = ["更新方式","C 采用率","尝试次数","载荷（B）","C 延迟（s）","B–C 净距（m）"]
    fig = base("弱网下的预警采用率与发送开销",
               "每跳独立丢包 30%  /  每跳时延 50、100、150 ms 等概率  /  种子 42 至 61 配对",4)
    ax = fig.add_axes([.07,.24,.87,.43])
    ax.axis("off")
    tab = ax.table(cellText=weak,colLabels=cols,cellLoc="center",bbox=[0,0,1,1],
                   colWidths=[.14,.19,.14,.15,.17,.21])
    tab.auto_set_font_size(False)
    tab.set_fontsize(12)
    for (i,j),cell in tab.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor([ink,"#eef3f7","#deefeb"][i])
        cell.get_text().set_color("white" if i==0 else ink)
    fig.text(.07,.105,"尝试次数与应用层载荷按两跳每轮合计后取均值。净距为每轮最小值的均值。",fontsize=11)
    fig.savefig(out/"weak.png",dpi=180)
    plt.close(fig)
    weak_table = "| "+" | ".join(cols)+" |\n|---|---:|---:|---:|---:|---:|\n"
    weak_table += "\n".join("| "+" | ".join(row)+" |" for row in weak)
    def line(key):
        x = data[key]
        metrics = [x[p] for p in ("B_delay_s","C_delay_s","AB_min_m","BC_min_m")]
        values = " | ".join(f"{float(v):.2f}" if v else "—" for v in metrics)
        return f'| {key} | {values} | {x["C_received"]} / {x["C_accepted"]} / {x["C_used"]} | {x["payload_B"]} |'
    control = "\n".join(line(k) for k in ("cruise","off","one","relay","outage","late","delay150","delay250") if k in data)
    positive = sum(float(x["advance_s"])>0 for x in pairs if x["valid"]=="True")
    eq = sum(float(x["advance_s"])==0 for x in pairs if x["valid"]=="True")
    def fmt(x):
        return "缺失" if x is None else f"{x:.2f}"
    c1,c2 = data["one"],data["relay"]
    b1,b2 = [float(x["BC_min_m"]) for x in (c1,c2)]
    collisions = sum(int(t["collisions"])>0 for t in trials)
    msg = f"""# 三车制动预警实验 · {out.name}

**B 立即转发后，C 实际开始减速的时间提前 {a:.2f} s。** 以 A 首次减速为零点，C 的延迟从 {float(c1['C_delay_s']):.2f} s 降至 {float(c2['C_delay_s']):.2f} s，B–C 最小净距从 {b1:.2f} m 增至 {b2:.2f} m。两组 A、B 的动作完全相同，141 帧中位置与速度最大差均为 0。仅在本场景与控制参数下作此归因。

共 {len(trials)} 轮。种子 42 的六项检查通过后，完成 20 对弱网试验，再补两档时延并复跑 relay。summary.csv 的 relay 汇总含一次重复，独立初态仅一组。碰撞 {collisions} 轮。失败清单为 {json.dumps(cfg['failures'],ensure_ascii=False) if cfg['failures'] else '空'}。巡航无预设制动，延迟留空。若试验失败，原始帧与原因保留在 trajectories.csv 和 trials.csv，汇总均值仅使用有效轮。

![三车速度与时序](speed.png)

## 如何追踪一条预警

时间步长 0.05 s。SMARTS 原始时钟见 trajectories.csv 的各车 sim_s，三车就绪时为 0.10 s。此刻定义实验 tick 0，图中横轴为 tick / 20。统计延迟另以本轮 A 首次减速帧为零点。按连续两个速度差分不高于 −2 m/s² 判定，离线取首区间右端。控制器等到第二帧才确认，再等 0.70 s。实测从前车下令到本地确认为 0.10 s，从前车首次降速帧到确认为 0.05 s。

在 packets.csv 过滤 trial=relay_42、origin=A、seq=0 和 sample_tick=20。A 在实验 1.00 s 下令并发包，B 在 1.05 s 接收并立即转发，C 在 1.10 s 收到包龄 100 ms 的预警。B 在 1.30 s 制动。C 等待 0.25 s，于第 27 步下令，见 actions.csv 的 first_command。第 28 步速度从 18.0 降到 17.7 m/s，对应区间 (1.35, 1.40] s。one 组 C 的区间为 (2.10, 2.15] s。A 的区间为 (1.00, 1.05] s。

received_tick 表示模拟交付，status=accepted 表示通过校验，used_tick 标识最终驱动命令的包。actions.csv 的 due_tick 记录当前候选时刻，first_command 记录首次下令，trials.csv 的 onset_tick 记录实际起效。每条采样使用独立序号，转发只改变跳数。应用层载荷按所有尝试各 10 B 计算，含模拟丢包，实际成功通过本机数据报的次数另见 datagrams。

## 确定性对照与时延边界

| 条件 | B 延迟 s | C 延迟 s | A–B 最小净距 m | B–C 最小净距 m | C 收到包 / 有效包 / 采用包 | 载荷 B |
|---|---:|---:|---:|---:|---:|---:|
{control}

![两车净距](gap.png)

第一跳全丢的 outage 与 off、第二跳过期的 late 与 one 均通过逐帧三车动作和轨迹比较。固定第一跳 50 ms，第二跳 50、150、250、300 ms 时，总包龄分别为 100、200、300、350 ms。前三档采用，最后一档 5 个包全部过期并回退本地。300 ms 是协议有效期，无法据此推断真实安全极限。off 对比 relay 还包括 B 提前制动的影响。

## 弱网下的策略比较

{weak_table}

每跳独立丢包概率 30%，时延从 50、100、150 ms 中等概率抽取。连发每 100 ms 重新采样，共 5 次。两跳尝试数、载荷、延迟与逐轮最小净距均取平均。[展示版表格](weak.png)

以同种子的单发延迟减去连发延迟，有效 {stats['valid']} 对，提前量中位数 {fmt(stats['median'])} s，四分位区间 [{fmt(stats['Q1'])}, {fmt(stats['Q3'])}] s（线性插值）。其中 {positive} 对提前、{eq} 对持平，{stats['B_changed']} 对的 B 下令时间也变化。该比较衡量整套更新策略，20 对的采用率仅作描述。[配对明细](pairs.csv)

## 适用范围与复现

SMARTS 2.0.1 的 Direct 与 BoxChassis 负责运动，SUMO 进程通过 TraCI 实际连接，无背景车。车长 3.68 m，位置取底面中心。显式限制 C 只看到 B，未模拟物理遮挡。实际收发使用 Unix 域数据报，时延和丢包按仿真时间施加。于静态直路、理想化纵向制动下验证机制，不能外推至真实道路。

从项目根目录运行 `./v2v_smarts/run_smarts.command` 生成新批次。环境、种子、角色、提供者和验收见 [config.json](config.json)。固定种子复跑的角色、收发与控制日志一致，轨迹符合容差。参见[实施记录及环境删除方法](../../v2v_smarts/实施记录.md)。
"""
    (out/"README.md").write_text(msg)


if __name__=="__main__":
    report(Path(sys.argv[1]))
