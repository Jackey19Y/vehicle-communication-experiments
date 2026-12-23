"""Match CAN indicators to nuScenes Mini or Trainval annotations."""
import argparse
import csv
import json
import math
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUT = BASE / "signal_audit"
US = 1_000_000


def table(name, split="mini"):
    # sample_data and ego_pose have millions of records in Trainval.
    decoder = json.JSONDecoder()
    with (BASE / ("v1.0-"+split) / (name+".json")).open() as stream:
        buf = stream.read(1 << 20).lstrip()
        if not buf.startswith("["):
            raise ValueError(name)
        pos = 1
        while True:
            while pos < len(buf) and buf[pos] in " \r\n\t,":
                pos += 1
            if pos < len(buf) and buf[pos] == "]":
                return
            if pos < len(buf):
                try:
                    row, pos = decoder.raw_decode(buf, pos)
                except json.JSONDecodeError:
                    pass
                else:
                    yield row
                    continue
            chunk = stream.read(1 << 20)
            if not chunk:
                raise ValueError("Truncated or invalid table: "+name)
            buf, pos = buf[pos:] + chunk, 0


def write(name, rows):
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def episodes(rows, gap=2.1):
    times = [r["utime"] for r in rows]
    for side in ("left", "right"):
        active = [i for i,r in enumerate(rows) if r[side+"_signal"] == 1]
        starts = []
        for i in active:
            if not starts or times[i]-times[starts[-1][-1]] > gap*US:
                starts.append([])
            starts[-1].append(i)
        for indices in starts:
            i = indices[0]
            t = times[i]
            lo = bisect_right(times,t-2*US)-1
            hi = bisect_right(times,t+3*US-1)
            span = lo >= 0 and hi < len(rows)
            gaps = [times[j]-times[j-1] for j in range(lo+1,hi+1)] if span else []
            covered = span and all(0 < g <= 800000 for g in gaps)
            quiet = span and not any(r["left_signal"] or r["right_signal"]
                                        for r in rows[lo:i])
            clean = quiet and len(indices)>=2 and not any(
                r["left_signal"] and r["right_signal"] for r in rows[i:hi+1])
            yield dict(side=side,first_us=t,previous_us=times[i-1] if i else None,
                       last_us=times[indices[-1]],on_count=len(indices),
                       span_ok=span,quiet_history=quiet,max_gap_ms=max(gaps)/1000 if gaps else None,
                       candidate=clean and covered,
                       review=clean and not covered and all(0 < g <= 1100000 for g in gaps))


def scan(names, split):
    mini,events = {},[]
    n,positive = 0,0
    for file in sorted((BASE/"can_bus").glob("scene-*_vehicle_monitor.json")):
        name = file.name.split("_")[0]
        rows = sorted(json.loads(file.read_text()),key=lambda r:r["utime"])
        n += 1
        if name in names:
            mini[name] = rows
        found = list(episodes(rows))
        positive += bool(found)
        events.extend({"scene": name, split: name in names, **item} for item in found)
    write("can_events.csv",events)
    print("CAN scenes, with indicators, episodes, candidates, candidate scenes:",
          n,positive,len(events),sum(e["candidate"] for e in events),
          len({e["scene"] for e in events if e["candidate"]}))
    return mini, [e for e in events if e[split]]


def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--split",choices=("mini","trainval"),default="mini")
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    split = args.split
    OUT = args.output or BASE / ("signal_audit" if split=="mini" else "trainval_audit")
    OUT.mkdir(exist_ok=True)
    scenes = {s["token"]:s["name"] for s in table("scene",split)}
    monitors, events = scan(set(scenes.values()),split)
    if not monitors:
        raise ValueError("No matching CAN bus data")
    print("Metadata scenes, matched CAN, candidate events:",len(scenes),len(monitors),
          sum(e["candidate"] for e in events))
    by_scene = defaultdict(list)
    for sample in table("sample",split):
        by_scene[scenes[sample["scene_token"]]].append((sample["timestamp"],sample["token"]))
    keys = {k for name in monitors for _,k in by_scene[name]}
    pose_ids = {x["ego_pose_token"]:x["sample_token"] for x in table("sample_data",split)
                if x["is_key_frame"] and "/LIDAR_TOP/" in x["filename"] and x["sample_token"] in keys}
    ego = {pose_ids[x["token"]]:x for x in table("ego_pose",split) if x["token"] in pose_ids}
    if keys != ego.keys():
        raise ValueError("Missing keyframe poses")
    classes = {c["token"]:c["name"] for c in table("category",split)}
    inst = {i["token"]:classes[i["category_token"]] for i in table("instance",split)}
    attrs = {a["token"]:a["name"] for a in table("attribute",split)}
    records = defaultdict(dict)
    for a in table("sample_annotation",split):
        if a["sample_token"] not in keys:
            continue
        k = a["instance_token"]
        kind = inst[k]
        if kind.startswith(("human.pedestrian.","vehicle.")):
            records[a["sample_token"]][k] = dict(xyz=a["translation"],quat=a["rotation"],
                wlh=a["size"],attrs=[attrs[x] for x in a["attribute_tokens"]],
                visibility=a["visibility_token"])
    aligned, windows, overview = [],[],[]
    for name,seq in sorted(by_scene.items()):
        seq.sort()
        rows = monitors.get(name)
        if not rows:
            overview.append(dict(scene=name,side="",first_us=None,max_gap_ms=None,relative_s=None,
                                 mode="missing_can",ped=0,bike=0,bike_unconfirmed=0,vehicle=0,parked=0))
            continue
        utimes = [r["utime"] for r in rows]
        for t,key in seq:
            index = bisect_right(utimes,t)-1
            can = rows[index] if index>=0 and t-utimes[index]<=750000 else {}
            aligned.append(dict(scene=name,sample=key,time_us=t,can_us=can.get("utime"),
                age_ms=(t-can["utime"])/1000 if can else None,
                **{field:can.get(field) for field in
                   ["left_signal","right_signal","brake","brake_switch","vehicle_speed","steering"]}))
        local = [e for e in events if e["scene"]==name]
        controls = [] if local else [dict(side="none",first_us=utimes[len(rows)//2],candidate=False)]
        for ev in local+controls:
            t0 = ev["first_us"]
            pre = [i for i,(t,_) in enumerate(seq) if t<=t0-2*US]
            post = [i for i,(t,_) in enumerate(seq) if t>=t0+3*US]
            cohort = Counter()
            mode = "control" if ev["side"]=="none" else "signal" if ev["candidate"] else "excluded"
            if ev.get("review"):
                mode = "review"
            if not pre or not post:
                mode = "short" if mode!="excluded" else mode
            elif mode!="excluded":
                samples = seq[pre[-1]:post[0]+1]
                if max(b[0]-a[0] for a,b in zip(samples,samples[1:]))>800000:
                    mode = "gap"
                else:
                    anchor = next(k for t,k in reversed(samples) if t<=t0)
                    common = set.intersection(*(set(records[k]) for _,k in samples))
                    for target in sorted(common):
                        obs = records[anchor][target]
                        distance = math.dist(obs["xyz"][:2],ego[anchor]["translation"][:2])
                        if distance>30:
                            continue
                        category = inst[target]
                        label = "ped" if category.startswith("human.") else "bike" if category=="vehicle.bicycle" else "vehicle"
                        if category=="vehicle.bicycle" and "cycle.with_rider" not in obs["attrs"]:
                            label = "bike_unconfirmed"
                        if "vehicle.parked" in obs["attrs"]:
                            label = "parked"
                        cohort[label]+=1
                        series = [dict(dt=(t-t0)/US,time_us=t,ego_xyz=ego[k]["translation"],
                                     ego_quat=ego[k]["rotation"],**records[k][target]) for t,k in samples]
                        windows.append(dict(scene=name,mode=mode,signal=ev["side"],first_us=t0,
                            instance=target,category=category,label=label,range_m=distance,
                            history=[x for x in series if x["dt"]<=0],
                            future=[x for x in series if x["dt"]>0]))
            overview.append(dict(scene=name,side=ev["side"],first_us=t0,max_gap_ms=ev.get("max_gap_ms"),
                relative_s=(t0-seq[0][0])/US,mode=mode,**{k:cohort[k] for k in
                ("ped","bike","bike_unconfirmed","vehicle","parked")}))
    write("aligned.csv",aligned)
    write(split+".csv",overview)
    with (OUT/"windows.jsonl").open("w") as stream:
        for w in windows:
            stream.write(json.dumps(w,allow_nan=False)+"\n")
    print("Samples, aligned, windows:",len(aligned),sum(a["can_us"] is not None for a in aligned),len(windows))
    print(Counter((w["mode"],w["label"]) for w in windows))


if __name__=="__main__":
    main()
