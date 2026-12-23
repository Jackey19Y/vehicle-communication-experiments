"""Change only the indicator input of the same held-out SMART reranker."""
import csv
from itertools import combinations

import numpy as np
import torch

from turn_train import OUT, TurnAdapter, features, train

DEST = OUT / "counterfactual"
VOCAB = ("none", "left", "right")
PAIRS = list(combinations(range(3), 2))


def export(name, rows):
    with (DEST/name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


@torch.no_grad()
def intervene(model, x):
    return torch.stack([model(x, torch.full((len(x),), k)).softmax(1)
                        for k in range(3)], dim=1)


def evaluate(rows, data):
    past, paths, target = [torch.Tensor(data[k]) for k in ("past","paths","target")]
    x = features(past, paths, torch.Tensor([r["label"]=="ped" for r in rows]))
    observed = torch.tensor([VOCAB.index(r["signal"]) for r in rows])
    errors = (paths-target[:,None]).norm(dim=-1)
    teacher = (-errors.mean(-1)/.5).softmax(1)
    folds = np.array([int(r["fold"]) for r in rows])
    logs = np.array([r["log"] for r in rows])
    probs = torch.full((len(rows), 3, paths.size(1)), float("nan"))
    for fold in range(5):
        test = folds==fold
        assert test.any() and set(logs[test]).isdisjoint(logs[~test])
        ranker = train(x[~test],observed[~test],teacher[~test])
        probs[test] = intervene(ranker, x[test])
    assert torch.isfinite(probs).all()
    torch.testing.assert_close(probs.sum(2),torch.ones(len(rows),3))
    index = torch.arange(len(rows))
    original = np.load(OUT/"oof_probs.npz")["turn"]
    drift = np.max(np.abs(original-probs[index,observed].numpy()))
    assert drift < 1e-6, drift
    print("max factual probability difference",drift)
    # Also exercise the saved all-data model separately. Never pool its outputs with OOF.
    ckpt = torch.load(OUT/"turn.pt",map_location="cpu",weights_only=True)
    assert ckpt["backbone"]==str(data["frozen"]) and tuple(ckpt["signal_vocab"])==VOCAB
    final = TurnAdapter()
    final.load_state_dict(ckpt["weights"],strict=True)
    full = intervene(final.eval(),x)
    assert torch.isfinite(full).all()
    return probs.double().numpy(), full.double().numpy()


def contrast(rows, probs, paths):
    weights = probs / probs.sum(2,keepdims=True)
    mean_xy = np.einsum("nsk,nktd->nstd",weights,paths)
    top = probs.argmax(axis=2)
    best = paths[np.arange(len(paths))[:,None],top]
    cases,summary = [],[]
    labels = np.array([r["label"] for r in rows])
    for a,b in PAIRS:
        tag = VOCAB[a]+"_vs_"+VOCAB[b]
        diff = mean_xy[:,b]-mean_xy[:,a]
        shift = np.linalg.norm(diff,axis=-1)
        tv = .5*np.abs(weights[:,a]-weights[:,b]).sum(1)
        change = top[:,a]!=top[:,b]
        jump = np.linalg.norm(best[:,b,-1]-best[:,a,-1],axis=-1)
        for i,r in enumerate(rows):
            cases.append(dict(row=i,scene=r["scene"],instance=r["instance"],fold=r["fold"],
                              label=r["label"],observed=r["signal"],pair=tag,
                              top_a=top[i,a],top_b=top[i,b],changed=int(change[i]),
                              total_variation=tv[i],top_end_m=jump[i],
                              mean_path_shift_m=shift[i].mean(),end_shift_m=shift[i,-1],
                              dx_m=diff[i,-1,0],dy_m=diff[i,-1,1]))
        for group in ("all","ped","vehicle"):
            choose = labels==group if group!="all" else np.ones(len(rows),bool)
            end = shift[choose,-1]
            summary.append(dict(group=group,pair=tag,n=int(choose.sum()),
                top_changed=int(change[choose].sum()),mean_tv=tv[choose].mean(),
                mean_shift_m=end.mean(),median_shift_m=np.median(end),
                p90_shift_m=np.quantile(end,.9),max_shift_m=end.max(),
                mean_signed_lateral_m=diff[choose,-1,1].mean(),
                top_shift_over_1m=int((jump[choose]>1).sum())))
            print(group,tag,choose.sum(),change[choose].sum(),np.round(
                  [end.mean(),np.median(end),end.max(),tv[choose].mean()],5))
    export("cases.csv",cases)
    export("summary.csv",summary)
    return mean_xy


def observed_check(rows, probs, paths, gt):
    # Same outcomes for all three inputs. A test of compatibility with observed data.
    err = np.linalg.norm(paths[:,:,-1]-gt[:,None,-1],axis=2)
    fde = np.einsum("nsk,nk->ns",probs,err)
    codes = np.array([VOCAB.index(r["signal"]) for r in rows])
    logs = np.array([r["log"] for r in rows])
    results = []
    for k in (0,1,2):
        idx = np.flatnonzero(codes==k) if k else np.flatnonzero(codes)
        observed = fde[idx,codes[idx]]
        _,inv = np.unique(logs[idx],return_inverse=True)
        counts = np.bincount(inv)
        boot = np.random.default_rng(42).integers(len(counts),size=(3000,len(counts)))
        for name,j in (("off",np.zeros_like(idx)),("swap",3-codes[idx])):
            alt = fde[idx,j]
            delta = observed-alt
            sums = np.bincount(inv,weights=delta)
            means = sums[boot].sum(1)/counts[boot].sum(1)
            lo,hi = np.quantile(means,[.025,.975])
            results.append(dict(recorded=VOCAB[k] if k else "either",alternative=name,
                n=len(idx),logs=len(counts),recorded_fde_m=observed.mean(),
                alternative_fde_m=alt.mean(),delta_m=delta.mean(),lo_m=lo,hi_m=hi))
            print(results[-1]["recorded"],name,len(idx),np.round(
                [observed.mean(),alt.mean(),delta.mean(),lo,hi],5))
    export("observed_check.csv",results)


def main():
    DEST.mkdir(exist_ok=True)
    with (OUT/"selected.csv").open() as f:
        rows = list(csv.DictReader(f))
    data = np.load(OUT/"rollouts.npz")
    paths = data["paths"].astype(float)
    assert len(rows)==len(paths)
    probs,full = evaluate(rows,data)
    mean_xy = contrast(rows,probs,paths)
    observed_check(rows,probs,paths,data["target"])
    np.savez_compressed(DEST/"interventions.npz",signals=VOCAB,oof_probs=probs,
                        oof_mean_xy=mean_xy,full_model_probs=full)


if __name__=="__main__":
    main()
