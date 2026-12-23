import csv
import hashlib
import shutil
import json
import platform
import subprocess
import sys
import traceback
from contextlib import ExitStack
from datetime import datetime
from importlib.metadata import version

from network import Network, CASES
from metrics import evaluate, compare, summarize, paired
from runner import ROOT, HERE, STARTS, build_scene, closed_loop


def write(path, rows):
    keys = dict.fromkeys(k for row in rows for k in row)
    with path.open("w",encoding="utf-8-sig",newline="") as stream:
        w = csv.DictWriter(stream,fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def batch():
    out = ROOT/"results_smarts"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print("RESULT",out,flush=True)
    trials, runs, checked = [], {}, {}
    cfg = dict(python=sys.executable,version=sys.version,machine=platform.machine(),
               git=subprocess.check_output(["git","-C",str(ROOT/"SMARTS"),"rev-parse","HEAD"],text=True).strip(),
               packages={p:version(p) for p in ("smarts","gymnasium","pybullet","eclipse-sumo","sumo-data","numpy","matplotlib")},
               scene=str(HERE/"scenario"),starts=STARTS,dt=.05,limit=140,v0=18,gap=18,brake=-6,
               event_tick=20,local_frames=2,threshold=-2,wait_ticks=14,alert_wait=5,ttl_ticks=6,
               sample_stride=2,network="AF_UNIX SOCK_DGRAM !BBBHIB, Random('seed:edge:seq'), empty delays = 1..3 ticks",
               cases={k:c._asdict() for k,c in CASES.items()},runs={},checks=checked)
    scene = build_scene(STARTS)
    cfg["clock"] = dict(tick="t=0 at valid reset; s=tick/20",sim="SMARTS elapsed_sim_time in seconds",
                        delay="first interval end minus A first interval end")
    cfg["source_sha256"] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in [*HERE.glob("*.py"),scene/"map.net.xml",HERE/"run_smarts.command"]}
    for file in ("freeze.txt","conda-explicit.txt"):
        if (HERE/"logs"/file).exists():
            shutil.copyfile(HERE/"logs"/file,out/file)
    def save():
        cfg["failures"] = {x["trial"]:x["failure"] for x in trials if x["failure"]}
        (out/"config.json").write_text(json.dumps(cfg,indent=2,ensure_ascii=False))
        for i,name in enumerate(("trajectories","actions","packets")):
            write(out/(name+".csv"),[dict(trial=k,case=cfg["runs"][k]["case"],seed=cfg["runs"][k]["seed"],**r)
                                      for k,v in runs.items() for r in v[i]])
        write(out/"trials.csv",trials)
        write(out/"summary.csv",summarize(trials))
        (out/"README.md").write_text("# SMARTS 运行记录\n\n"+json.dumps(checked,indent=2)+
                                    "\n\n失败清单 "+json.dumps(cfg["failures"],ensure_ascii=False))

    def run(key,seed=42,repeat=False):
        uid = f"{key}_{seed}"+("_repeat" if repeat else "")
        meta = cfg["runs"][uid] = dict(case=key,seed=seed)
        frames, acts, log, error = [], [], [], ""
        try:
            with ExitStack() as stack:
                n = Network(key,seed,stack)
                log = n.log
                closed_loop(scene,seed,key=="cruise",n,frames,acts,meta)
        except Exception as exc:
            error = repr(exc)
            (out/(uid+".log")).write_text(traceback.format_exc())
        runs[uid] = (frames,acts,log,meta)
        item = evaluate(key,seed,frames,acts,log,error)
        item.update(trial=uid,repeat=repeat)
        trials.append(item)
        print(uid, item["failure"] or "OK",item["C_delay_s"],item["C_source"],item["attempts"],flush=True)
        return item

    def gate(name, passed):
        checked[name] = bool(passed)
        if not passed:
            save()
            raise RuntimeError(f"Failed {name}, see {out}")

    base = {k:run(k) for k in ("cruise","off","one","relay","outage","late")}
    save()
    gate("first_six",all(not x["failure"] for x in trials))
    gate("cruise",not base["cruise"]["attempts"] and all(
        abs(f[p+"_gap_m"]-18)<.01 for f in runs["cruise_42"][0] for p in ("AB","BC")))
    for a,b,roles in (("one","relay","AB"),("off","outage","ABC"),("one","late","ABC")):
        result = compare(runs[a+"_42"],runs[b+"_42"],roles)
        checked[a+"_"+b] = result
        gate(a+"_"+b+"_passed",result["passed"])
    one, relay, late = (base[k] for k in ("one","relay","late"))
    gate("initial",runs["one_42"][0][0]==runs["relay_42"][0][0])
    gate("backend",all(x["sumo_process"] and x["chassis"]==["BoxChassis"]*3 for x in cfg["runs"].values()))
    gate("local_detection",all(x[r+"_detect_from_prev_cmd_s"]==.10 for key,x in base.items()
                               if key!="cruise" for r in "BC"))
    gate("timing",relay["A_command_tick"]==20 and relay["B_first_rx_tick"]==21
         and relay["C_first_rx_tick"]==22 and relay["C_command_tick"]==27
         and relay["C_used"] and relay["C_first_rx_tick"]<relay["B_command_tick"])
    gate("visibility",all(a["lead_id"]==runs["relay_42"][0][0]["B_vehicle"]
                          for a in runs["relay_42"][1] if a["role"]=="C"))
    gate("fallback",not one["C_received"] and one["B_used"] and one["C_source"]=="local"
         and late["expired"]==5 and not late["C_accepted"] and late["C_source"]=="local"
         and base["outage"]["attempts"]==5 and base["outage"]["datagrams"]==0)
    checked["advance_s"] = round(one["C_delay_s"]-relay["C_delay_s"],4)
    print("first six verified",checked,flush=True)
    save()
    for seed in range(42,62):
        for key in ("single","lossy"):
            run(key,seed)
        if seed%5==1:
            save()
    pairs, stats = paired(trials)
    write(out/"pairs.csv",pairs)
    checked["weak"] = stats
    for seed in range(42,62):
        s, m = runs[f"single_{seed}"][2], runs[f"lossy_{seed}"][2]
        def sample(log):
            return [(p["link"],p["loss_draw"],p["delay_tick"]) for p in log if p["seq"]==0]
        if sample(s)!=sample(m):
            gate("paired_samples",False)
    checked["paired_samples"] = True
    if checked["advance_s"]>0:
        for key in ("delay150","delay250"):
            item = run(key)
            gate(key,not item["failure"] and item["C_used"] and
                 compare(runs["one_42"],runs[key+"_42"],"AB")["passed"])
    for key,age in [("relay",100),("delay150",200),("delay250",300),("late",350)]:
        if key+"_42" in runs:
            ages = [p["age_ms"] for p in runs[key+"_42"][2] if p["link"]=="B-C"]
            gate(key+"_age",ages==[age]*5)
    repeated = run("relay",repeat=True)
    a,b = runs["relay_42"],runs["relay_42_repeat"]
    gate("replay",not repeated["failure"] and a[3]["roles"]==b[3]["roles"]
         and a[1:3]==b[1:3] and compare(a,b)["passed"])
    save()
    print("verified",checked,flush=True)
    return out


if __name__ == "__main__":
    directory = batch()
    from reporting import report
    report(directory)
