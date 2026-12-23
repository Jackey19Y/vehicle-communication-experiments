"""Log-held-out turn-signal probe on the output of audit_signals.py --split trainval."""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
AUDIT = ROOT / "trainval_audit"
DEST = AUDIT / "probe"


def export(name, items):
    with (DEST / name).open("w", newline="") as out:
        w = csv.DictWriter(out, fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)


def prepare(item):
    history = item["history"]
    future = item["future"]
    assert history[0]["dt"] <= -2 and history[-1]["dt"] <= 0 < future[0]["dt"]
    assert future[-1]["dt"] >= 3
    stamps = [s["time_us"] for s in history + future]
    assert all(0 < b-a <= 800000 for a,b in zip(stamps, stamps[1:]))
    anchor = history[-1]
    w,x,y,z = anchor["ego_quat"]
    angle = np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
    c,s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c,-s],[s,c]])
    origin = np.array(anchor["ego_xyz"][:2])

    def points(rows, name):
        return (np.array([a[name][:2] for a in rows])-origin) @ rotation

    # Input stops at the last annotation already available when CAN first lights up.
    features = [-anchor["dt"]]
    for field in ("xyz","ego_xyz"):
        pts = points(history, field)
        features.extend(pts[-1])
        for interval in (.5,1.5):
            j = min(range(len(history)-1),key=lambda i:abs(history[i]["dt"]-anchor["dt"]+interval))
            features.extend((pts[-1]-pts[j])/(anchor["dt"]-history[j]["dt"]))
    times = [a["dt"] for a in future]
    truth = [np.interp(3.,times,axis) for axis in points(future,"xyz").T]
    delta = np.array(truth)-points(history,"xyz")[-1]
    return features, delta


def predict(x, y, folds):
    pred = np.empty_like(y)
    for fold in range(5):
        test = folds == fold
        train = ~test
        a,b = x[train],y[train]
        z = (x-a.mean(0))/np.maximum(a.std(0),1e-6)
        gram = z[train].T @ z[train]+10*np.eye(z.shape[1])
        weights = np.linalg.solve(gram, z[train].T @ (b-b.mean(0)))
        pred[test] = z[test] @ weights+b.mean(0)
    return np.linalg.norm(pred-y, axis=1)


def evaluate(rows):
    features, labels = zip(*(prepare(r) for r in rows))
    x,y = np.array(features), np.array(labels)
    sig = np.array([[a["signal"]==s for s in ("left","right")] for a in rows])
    folds = np.array([r["fold"] for r in rows])
    base = predict(x,y,folds)
    extra = predict(np.column_stack((x,sig)),y,folds)
    assert np.isfinite(base+extra).all()
    logs = np.array([r["log"] for r in rows])
    for r,a,b in zip(rows,base,extra):
        r["base_error_m"],r["signal_error_m"] = a,b
    for mode in ("signal","control"):
        use = np.array([r["mode"]==mode for r in rows])
        ids,inv = np.unique(logs[use],return_inverse=True)
        changes = np.bincount(inv,weights=(extra-base)[use])
        sizes = np.bincount(inv)
        idx = np.random.default_rng(42).integers(len(ids),size=(2000,len(ids)))
        sampled = changes[idx].sum(1)/sizes[idx].sum(1)
        lo,hi = np.quantile(sampled,[.025,.975])
        yield dict(label=rows[0]["label"],mode=mode,logs=len(ids),windows=int(use.sum()),
                   baseline_m=base[use].mean(),signal_m=extra[use].mean(),
                   delta_m=(extra-base)[use].mean(),lo_m=lo,hi_m=hi)


def main():
    DEST.mkdir(exist_ok=True)
    scenes = json.loads((ROOT/"v1.0-trainval/scene.json").read_text())
    logs = {x["name"]:x["log_token"] for x in scenes}
    ids = np.random.default_rng(42).permutation(sorted(set(logs.values())))
    folds = {log:i%5 for i,log in enumerate(ids)}
    kept = []
    with (AUDIT/"windows.jsonl").open() as stream:
        for line in stream:
            item = json.loads(line)
            if item["mode"] not in ("control","signal") or item["label"] not in ("ped","vehicle","bike"):
                continue
            log = logs[item["scene"]]
            item.update(log=log,fold=folds[log])
            kept.append(item)
    keys = {(a["scene"],a["first_us"],a["instance"]) for a in kept}
    assert len(keys)==len(kept)
    with (DEST/"candidates.jsonl").open("w") as out:
        for item in kept:
            out.write(json.dumps(item, allow_nan=False)+"\n")
    scores = []
    for label in ("ped","vehicle"):
        scores.extend(evaluate([a for a in kept if a["label"]==label]))
    export("scores.csv",scores)
    export("index.csv",[{k:r.get(k) for k in ("scene","log","fold","first_us","signal",
          "instance","category","label","range_m","base_error_m","signal_error_m")} for r in kept])
    print(Counter((item["mode"],item["label"]) for item in kept))
    for rec in scores:
        print(rec)


if __name__ == "__main__":
    main()
