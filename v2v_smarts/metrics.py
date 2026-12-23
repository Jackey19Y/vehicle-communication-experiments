"""Offline analysis. A braking interval is indexed by its right endpoint."""
from statistics import mean, median, quantiles
from geometry import DT


def onset(rows, role):
    key = role+"_v_mps"
    prev = False
    for a,b in zip(rows, rows[1:]):
        if key not in a or key not in b:
            return None
        hit = (b[key]-a[key])/DT <= -2
        if prev and hit:
            return a["tick"]
        prev = hit
    return None


def diff(t, origin):
    return None if t is None or origin is None else (t-origin)/20


def evaluate(key, seed, frames, acts, packets, error):
    cruise = key=="cruise"
    first = {r:onset(frames,r) for r in "ABC"}
    out = dict(case=key,seed=seed,frames=len(frames),
               collisions=sum(f.get(r+"_collisions",0) for f in frames for r in "ABC"),
               attempts=len(packets),payload_B=10*len(packets),
               datagrams=sum(p["datagram"] for p in packets),
               expired=sum(p["status"]=="expired" for p in packets))
    failures = [error] if error else []
    for pair in ("AB","BC"):
        col = pair+"_gap_m"
        out[pair+"_min_m"] = min((f[col] for f in frames if col in f),default=None)
    for i,r in enumerate("ABC"):
        seq = [a for a in acts if a["role"]==r]
        cmd = next((a for a in seq if a["first_command"]),{})
        t = first[r]
        confirm = next((a["confirm_tick"] for a in seq if a["confirm_tick"] is not None),None)
        rec = [p for p in packets if p["link"][-1]==r and p["received_tick"] is not None]
        valid = [p for p in rec if p["status"]=="accepted"]
        prev_cmd = out.get("ABC"[i-1]+"_command_tick")
        v = dict(command_tick=cmd.get("tick"), onset_tick=t,
                 interval_start_s=(t-1)/20 if t else None, interval_end_s=t/20 if t else None,
                 delay_s=diff(t,first["A"]),confirm_tick=confirm,
                 detect_from_prev_cmd_s=diff(confirm,prev_cmd),
                 detect_from_prev_onset_s=diff(confirm,first["ABC"[i-1]]) if i else None,
                 source=cmd.get("source",""), received=len(rec), accepted=len(valid),
                 used=int(cmd.get("source")=="V2V"), origin=cmd.get("origin"),
                 seq=cmd.get("seq"), sample_tick=cmd.get("sample_tick"),
                 first_rx_tick=rec[0]["received_tick"] if rec else None,
                 valid_ages_ms=" ".join(str(p["age_ms"]) for p in valid))
        out.update({r+"_"+k:x for k,x in v.items()})
        if cruise:
            if cmd or t or any(abs(f.get(r+"_v_mps",0)-18)>.01 for f in frames):
                failures.append(r+":false brake or speed drift")
        elif t is None or not cmd:
            failures.append(r+":missing brake")
        elif t != cmd["tick"]+1 or frames[-1].get(r+"_v_mps",1)>1e-8:
            failures.append(r+":response or stopping failure")
        if sum(p["used_tick"] is not None for p in valid)!=v["used"]:
            failures.append(r+":message association")
    if any(p["status"]=="queued" for p in packets):
        failures.append("undelivered")
    out["failure"] = " | ".join(failures)
    return out


def compare(a, b, roles="ABC"):
    fa, aa, _, _ = a
    fb, ab, _, _ = b
    def commands(actions):
        return [(x["tick"],x["role"],x["a_mps2"],x["yaw_rad_s"]) for x in actions if x["role"] in roles]
    values = [max(abs(x[r+"_"+field]-y[r+"_"+field]) for x,y in zip(fa,fb) for r in roles)
              for field in ("x_m","y_m","v_mps")]
    return dict(steps=len(fa), equal_length=len(fa)==len(fb), actions_equal=commands(aa)==commands(ab),
                max_dx_m=values[0], max_dy_m=values[1], max_dv_mps=values[2],
                passed=len(fa)==len(fb)==141 and commands(aa)==commands(ab) and max(values)<=.05)


def summarize(trials):
    result = []
    for key in dict.fromkeys(x["case"] for x in trials):
        all_rows = [x for x in trials if x["case"]==key]
        rows = [x for x in all_rows if not x["failure"]]
        item = dict(case=key,runs=len(all_rows),valid=len(rows),failed=len(all_rows)-len(rows),
                    collisions=sum(x["collisions"] for x in all_rows),
                    C_received=sum(x["C_received"]>0 for x in rows),
                    C_accepted=sum(x["C_accepted"]>0 for x in rows),
                    C_used=sum(x["C_used"] for x in rows))
        for k in ("B_delay_s","C_delay_s","AB_min_m","BC_min_m","attempts","payload_B",
                  "datagrams","expired","B_detect_from_prev_cmd_s","C_detect_from_prev_cmd_s"):
            vals = [x[k] for x in rows if x[k] is not None]
            item[k+"_mean"] = round(mean(vals),6) if vals else None
        result.append(item)
    return result


def paired(trials):
    data = {(x["case"],x["seed"]):x for x in trials}
    pairs = []
    for seed in range(42,62):
        a,b = (data[k,seed] for k in ("single","lossy"))
        ok = not a["failure"] and not b["failure"]
        pairs.append(dict(seed=seed,valid=ok,single_s=a["C_delay_s"],lossy_s=b["C_delay_s"],
                          advance_s=round(a["C_delay_s"]-b["C_delay_s"],4) if ok else None,
                          B_changed=a["B_command_tick"]!=b["B_command_tick"] if ok else None))
    vals = [p["advance_s"] for p in pairs if p["valid"]]
    q = quantiles(vals,n=4,method="inclusive") if len(vals)>1 else [None]*3
    return pairs, dict(valid=len(vals),Q1=q[0],median=median(vals) if vals else None,Q3=q[2],
                       B_changed=sum(bool(p["B_changed"]) for p in pairs))
