"""Exact finite sequence enumeration and Gaussian integration. No learned model."""
import json
from itertools import product
from math import dist
from pathlib import Path
from src.v2 import PATHS, N, SD, REQ, K, lateral, smooth, simulate, score
from src.v3_abort import retreat
from src.mridm import accel, effective_gap


def rollout(path, pair, bits):
    x, v, m = 0., 16., []
    for i in range(40):
        z,T = pair[bits[i//10]]
        y = 3.6-lateral(path,i/20)
        dv = min(accel(effective_gap(12+.8*i-x,y,z),v,16,T=T),
                 accel(65+.8*i-x,v,16,T=T))
        vn = v+dv/20
        x += (v+vn)/40
        v = vn
        if i in (9,19,29):
            m.append(v)

    def future(commit, pos=x, speed=v):
        gmin = 44-pos
        start = 3.6-lateral(path,2)
        for i in range(40,80):
            z,T = pair[bits[i//10]]
            t = (i-40)/20
            gap = 12+.8*i-.65*t*t-pos
            y = start-(start-1.8)*smooth(t/2) if commit else start
            a = min(accel(effective_gap(gap,y,z),speed,16-1.3*t,-1.3,T=T),
                    accel(65+.8*i+.8*t*t-pos,speed,16+1.6*t,1.6,T=T))
            vn = speed+a/20
            pos += (vn+speed)/40
            speed = vn
            gmin = min(gmin,12+.8*(i+1)-.65*(t+.05)**2-pos)
        return gmin,pos
    G, end = future(True)
    return m,G,future(False)[1]-end


def summarize(data):
    out = {}
    n = len(data)
    count = sum(g<REQ for g,_,_ in data)
    for label in ("nearest","pair_05","v3_gate"):
        approve = sum(r[label] for _,_,r in data)
        fail = sum(r[label] for g,_,r in data if g<REQ)
        out[label] = dict(approve=approve/n, joint_error=fail/n,
                          unsafe_given_approval=fail/approve if approve else None,
                          false_among_unsafe=fail/count if count else None,
                          max_sequence_false=max((r[label] for g,_,r in data if g<REQ),default=None))
    return dict(sequences=n,unsafe=count/n,mean_G=sum(g for g,_,_ in data)/n,
                mean_q=sum(q for _,q,_ in data)/n,rules=out)


def run():
    base = json.loads(Path("results/v3_sandwich.json").read_text())
    pairs = base["lower"]["act_gate"]["by_first"]
    results = {}
    for idx,path in enumerate(PATHS):
        _,low,high,_ = pairs[min(idx,3)]
        pair = [low,high]
        (a,g0,*_), (b,g1,*_) = [simulate(theta,path) for theta in pair]
        D = dist(a,b)/.1
        assert g0 < REQ <= g1 and 0 < D < K
        cut = base["upper"][path]["act_cut"]
        rows = {}
        for bits in product((0,1),repeat=8):
            m,g,q = rollout(path,pair,bits)
            if min(bits)==max(bits):
                mu,G = (a,g0) if bits[0]==0 else (b,g1)
                assert abs(g-G)<1e-9 and dist(m,mu)<1e-9
            z = sum((x-y)*(w-y) for x,y,w in zip(m,a,b))/(.01*D)
            probs = dict(nearest=N.cdf(z-D/2),pair_05=N.cdf(z-N.inv_cdf(.95)),
                         v3_gate=N.cdf((score(m)-cut)/SD))
            rows[bits] = g,q,probs
        laws = dict(persistent=[rows[(i,)*8] for i in (0,1)],
                    at_commit=[rows[(i,)*4+(j,)*4] for i,j in product((0,1),repeat=2)],
                    every_block=list(rows.values()))
        stats = {k:summarize(v) for k,v in laws.items()}
        for rule in ("nearest","pair_05","v3_gate"):
            assert abs(stats["persistent"]["rules"][rule]["approve"]-
                       stats["at_commit"]["rules"][rule]["approve"])<1e-10
        assert stats["persistent"]["rules"]["v3_gate"]["max_sequence_false"]<=.05+1e-8
        results[path] = dict(pair=pair,means=[a,b],G=[g0,g1],D=D,
                             max_power=N.cdf(D-N.inv_cdf(.95)),cut=cut,laws=stats)
        print(path, pair, g0,g1, D)
        for k,r in stats.items():
            print(k, round(r["unsafe"],5), [round(s["unsafe_given_approval"],6)
                                              for s in r["rules"].values()])
    payload = dict(g_req=REQ,retreat=retreat(),paths=results)
    Path("results/sim_twins.json").write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    run()
