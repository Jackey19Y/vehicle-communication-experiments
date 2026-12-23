"""Fixed mixtures, with an oracle revealing the coupled pair index."""
from math import dist, log
from itertools import combinations
from src.v2 import N, PATHS, REQ, K, simulate, save

LAM = 1.7


def excess(d):
    # sup (power - lambda*size) in the dominating Gaussian experiment
    if d < 1e-10:
        return 0.
    t = log(LAM)/d
    return N.cdf(d/2-t)-LAM*N.cdf(-d/2-t)


def run():
    drivers = [(3+i/20, t) for i in range(81) for t in (1.3,1.4,1.5)]
    data = {x:[simulate(x,p)[:2] for p in PATHS] for x in drivers}
    candidates = []
    for a,b in combinations(drivers,2):
        if data[a][0][1] > data[b][0][1]:
            a,b = b,a
        ds = [dist(x[0],y[0])*10+1e-8 for x,y in zip(data[a],data[b])]
        gap = [y[1]-x[1]-1e-8 for x,y in zip(data[a],data[b])]
        safe = min(y[1] for y in data[b])
        unsafe = max(x[1] for x in data[a])
        if min(gap) > 0 and min(ds)<K:
            candidates.append(dict(low=a, high=b, D=ds, actual=min(gap),
                                   reference=gap[0], paths=gap,
                                   threshold=safe-REQ-1e-8 if unsafe<REQ-1e-8 else -1,
                                   cost=[excess(d) for d in ds]))
    result = {}
    for key in ("actual","reference","threshold"):
        pairs = sorted((r for r in candidates if r[key]>0),
                       key=lambda r:r[key],reverse=True)
        best = next(r for r in pairs if max(r["D"])<K-1e-6)
        # Try a fixed equal-weight two-component prior before any action draw.
        good = None
        for i,x in enumerate(pairs):
            for y in pairs[:i]:
                power = .05*LAM+max((u+v)/2 for u,v in zip(x["cost"],y["cost"]))
                # For adaptive paths give the oracle the better continuation per pair.
                power = max(power, .05*LAM+(max(x["cost"][3:])+max(y["cost"][3:]))/2)
                if power < .899999:
                    good = dict(bound_m=x[key],power_upper=power+1e-8,components=[x,y])
                    break
            if good:
                break
        assert good
        result[key] = dict(pair=best, mixture=good, lower_m=max(best[key],good["bound_m"]))
        print(key, best[key], good["bound_m"], good["power_upper"], best["low"], best["high"])
    result["fixed_actual_lower"] = {
        p:max(r["paths"][i] for r in candidates if r["D"][i]<K-1e-6)
        for i,p in enumerate(PATHS)}
    print(result["fixed_actual_lower"])
    save("lower",result)


if __name__=="__main__":
    run()
