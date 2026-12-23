"""Offline, printable experiment summary. Takes the batch results directly."""
def write_report(out, seed, cases, summary, sensitivity):
    data = {r["case"]: r for r in summary}
    n = summary[0]["runs"]
    single, burst = data["single"], data["lossy"]
    lead = data["one"]["C_delay_s"] - data["relay"]["C_delay_s"]
    rows = []
    for c in cases:
        r = data[c.key]
        t = r["C_delay_s"]
        color = "#08776a" if c.key in ("relay", "lossy") else "#8498aa"
        rows.append(f"""<tr><th>{c.title}</th>
        <td class="plot"><div style="width:{100*t/1.65:.2f}%;background:{color}"></div></td>
        <td>{t:.3f}</td><td>{r['C_used']}/{n}</td><td>{r['BC_min_m']:.2f}</td><td>{r['attempts']:.2f}</td></tr>""")
    pairs = list(zip(sensitivity[::2], sensitivity[1::2]))
    sens = "".join(f"""<tr><th>{a['local_s']:.2f} s</th><td>{a['C_delay_s']:.2f} s</td>
      <td>{b['C_delay_s']:.2f} s</td><td>{a['C_delay_s']-b['C_delay_s']:.2f} s</td></tr>""" for a,b in pairs)
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>三车制动预警实验｜本地通信验证</title>
<style>
*{{box-sizing:border-box}} body{{margin:0;background:#eef3f5;color:#142e40;font:16px/1.6 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;font-variant-numeric:tabular-nums}}
main{{max-width:960px;margin:24px auto;padding:5%;background:white}} header{{color:#08776a;letter-spacing:1px;font-size:13px;font-weight:700;border-top:4px solid;padding-top:13px}}
h1{{font-size:clamp(24px,4vw,34px);margin:18px 0 8px;line-height:1.3}}h2{{font-size:19px;margin:26px 0 8px}}p{{margin:8px 0}}b{{color:#08776a}}small,footer{{font-size:13px;color:#496273;display:block;margin-top:10px}}
section{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap}}th,td{{padding:7px 8px;text-align:right;border-bottom:1px solid #dae4ea}}th:first-child{{text-align:left;padding-left:0}}thead{{color:#4c6777;font-size:13px}}.plot{{width:29%;min-width:88px}}.plot div{{height:11px;border-radius:2px}}
aside{{background:#eef7f5;padding:14px 18px;margin:18px 0}}footer{{border-top:1px solid #a2b8c4;padding-top:12px;margin-top:22px}}
@media print{{@page{{size:A4;margin:13mm}}body{{font-size:13px}} main{{padding:0;margin:0}}h1{{font-size:24px}}h2{{font-size:16px;margin-top:16px}}td,th{{padding:4px 6px;font-size:12px}}aside{{margin:10px 0;padding:8px}}*{{print-color-adjust:exact;-webkit-print-color-adjust:exact}}}}
</style><main><header>V2V　/　三车制动预警实验　·　种子 {seed}–{seed+n-1}</header>
<h1>中间车转发预警，尾车提前 {lead:.2f} 秒制动</h1>
<p>头车A急刹，中间车B收到预警。只通知B时，尾车C要等B刹车后才能反应。B立即转发时，C可以在B开始制动前收到预警。A和C之间没有直连。</p>
<aside><b>理想两跳链路的第一条消息</b><br>以A制动为零点，B在50 ms收到并转发，C在100 ms收到。B在300 ms开始制动，C在350 ms开始制动。</aside>
<h2>尾车从头车制动到开始刹车，等了多久？</h2>
<section><table><thead><tr><th>通信条件</th><th class="plot">C制动延迟</th><th>均值（s）</th><th>C采用预警</th><th>B–C净距¹（m）</th><th>尝试发送²</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></section>
<small>¹ 每轮最小车身净距的均值。² 每轮两条链路合计发送尝试次数，含模拟丢包。只有两组弱网引入随机变化，其余组为确定性重复。</small>
<h2>多发几次，能抵消多少丢包？</h2>
<p>弱网每跳独立丢包30%，时延从50、100、150 ms中等概率抽取。A只发1次时，C有<b>{single['C_used']}/{n}</b>轮采用预警。改为每100 ms发一次、共5次后，C有<b>{burst['C_used']}/{n}</b>轮采用预警。平均每轮发送尝试从{single['attempts']:.2f}次增至{burst['attempts']:.2f}次。单发两跳理论成功率为0.7²，即49%。</p>
<p>消息有效期为300 ms。每跳延迟200 ms时，B能使用消息，C会丢弃累计延迟400 ms的消息。全部丢包时，三车轨迹与无通信组一致。</p>
<h2>本地反应越快，转发带来的提前量越小</h2>
<section><table><thead><tr><th>单车本地反应</th><th>无通信时C延迟</th><th>两跳时C延迟</th><th>相对无通信提前</th></tr></thead><tbody>{sens}</tbody></table></section>
<footer>三车初速18 m/s，初始净距18 m，制动减速度6 m/s²。默认本地反应0.80 s，收到有效预警后反应0.25 s，取先到的制动时刻。步长50 ms，未标明的正常链路每跳50 ms、无丢包。单进程使用Unix域数据报，每条载荷10字节。时延和丢包由程序注入，数值仅适用于本次纵向模型，不能据此估算真实无线性能或道路事故率。</footer>
</main></html>"""
    (out / "V2V-report.html").write_text(html, encoding="utf-8")
