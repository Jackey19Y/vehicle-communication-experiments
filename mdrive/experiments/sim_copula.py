"""Replay a frozen categorical law, never label it a decoder rollout."""
from collections import Counter
from math import asin, floor, log2, pi
from pathlib import Path
from random import Random
from statistics import correlation, pstdev
import json
from src.sim_copula import TokenLaw, N, quantiles, shocks

COUNT = 6000


def jsd(a,b):
    result = 0.
    for k in a.keys() | b.keys():
        p,q = a[k]/COUNT,b[k]/COUNT
        for u in (p,q):
            if u:
                result += u*log2(2*u/(p+q))/2
    return result


def audit(rows):
    out = []
    for context in ("open","close"):
        base = next(r for r in rows if r["context"]==context and r["u"]==0)
        initial = dict(zip(base["support"],base["prob"]))
        for r in rows:
            if r["context"]!=context:
                continue
            p = dict(zip(r["support"],r["prob"]))
            tv = .5*sum(abs(p.get(k,0)-initial.get(k,0)) for k in p.keys()|initial.keys())
            law = TokenLaw(r)
            assert abs(sum(a*b for a,b in zip(law.x,law.p))-r["x_mean"])<1e-5
            out.append(dict(context=context,u=r["u"],ego_code=r["ego_code"],
                            terminal_y=3.6-1.6*r["u"],same_support=p.keys()==initial.keys(),
                            tv=tv,shortfall_cm=r["extra_shortfall_cm"],sd_cm=r["sd_cm"]))
    return out


def run():
    saved = json.loads(Path("results/smart.json").read_text())
    rows = saved["rows"]
    law = TokenLaw(next(r for r in rows if r["context"]=="close" and r["u"]==0))
    other = TokenLaw(next(r for r in rows if r["context"]=="close" and r["u"]==.25))
    streams = [shocks(i,56,8) for i in range(COUNT)]
    assert streams[0]==shocks(0,56,8) and streams[0]!=shocks(0,57,8)
    out = []
    for mode in ("factor","ar1"):
        for gamma in (0.,.25,.5,.75,1.):
            rng = Random(3102)
            sums,first,second,paired,transitions = [],[],[],[],[]
            freq = Counter()
            for noise in streams:
                u = quantiles(noise,gamma,mode)
                choices = [law.draw(x) for x in u]
                sums.append(sum(x for _,x in choices))
                freq.update(t for t,_ in choices)
                paired.append(sums[-1]-sum(other.draw(x)[1] for x in u))
                for j,dest in enumerate((first,second)):
                    dest.append(N.inv_cdf(law.pit(choices[j][0],rng.random())))
                if u[0]>.5:
                    transitions.append(u[1]>.5)
            hist = Counter(floor(v/.05) for v in sums)
            if gamma==0:
                baseline=hist
            theoretical=.5+asin(gamma)/pi
            observed=sum(transitions)/len(transitions)
            assert abs(observed-theoretical)<.04
            tv=sum(abs(freq[i]/(8*COUNT)-p) for i,p in zip(law.ids,law.p))/2
            assert tv < .04
            record = dict(mode=mode,gamma=gamma,frequency_tv=tv,
                          randomized_pit_lag1=correlation(first,second),
                          four_s_sd=pstdev(sums),jsd_bits=jsd(hist,baseline),
                          paired_sd=pstdev(paired),p_repeat_upper=observed,
                          analytic_repeat_upper=theoretical)
            out.append(record)
            print(mode,gamma,*(round(record[k],5) for k in
                  ("frequency_tv","randomized_pit_lag1","four_s_sd","jsd_bits","p_repeat_upper")))
    result = dict(scope=saved["conditions"],trials=COUNT,dose=audit(rows),scan=out)
    Path("results/sim_copula.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    run()
