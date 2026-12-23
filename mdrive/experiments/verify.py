"""Independent checks of the reported constants. One small deterministic case.
Proves inequalities for the given outward-rounded boxes and witnesses using
Arb, not a proof that the implementation matches every possible driving model.
"""
from pathlib import Path
import json
import numpy as np
from src.pairs import PAIR,PATHS,R,quantile,cdf,roll,dist
from src.certificate import Design

def configs():
    raw=json.loads(Path("results/paired.json").read_text())
    c=Design(raw['boxes'],raw['slopes'])
    a,b=(np.asarray(raw['summary'][k]) for k in ['alpha_indices','beta_indices'])
    return raw,c,a,b

def verify_upper(c,a,b):
    # Every stored radius is treated as the exact real represented by that
    # binary float. No trust in NormalDist or the allocator is required here.
    sd=R('.003').sqrt()
    am,ap,bm,bp=([R(float(x)) for x in r[idx]] for r,idx in [(c.am,a),(c.ap,a),(c.bm,b),(c.bp,b)])
    for i in range(c.n):
        assert bm[i]<=am[i] and bp[i]<=ap[i]
        assert cdf(-am[i]/sd)+cdf(-ap[i]/sd)<R('.05')
        assert cdf(-bm[i]/sd)+cdf(-bp[i]/sd)<R('.1')
    # The floating point step below proposes one slope. Recheck the
    # full support inequality for that slope independently using balls.
    upper=np.minimum(c.base_hi,c.bm[b,None]+c.ap[a][None,:])
    lower=np.maximum(c.base_lo,-c.bp[b,None]-c.am[a][None,:])
    ks=np.argmin(c.gap+np.maximum(c.k*lower[:,:,None],c.k*upper[:,:,None]),axis=2)
    usable=0;limit=R('.20945')
    s=[[R(float(x)) for x in row] for row in c.s]
    for i in range(c.n):
        for j in range(c.n):
            lo=(s[i][0]-s[j][1]).max(-bp[i]-am[j])
            hi=(s[i][1]-s[j][0]).min(bm[i]+ap[j])
            if lo>hi:continue
            usable+=1
            k=ks[i,j];coef=R(float(c.k[k]))
            gap=R(float(c.r[i,k,1]))-R(float(c.r[j,k,0]))
            assert gap+(lo*coef).max(hi*coef)+R('0.00000001')<limit
    return dict(upper_neat_m=float(limit),all_pairs=c.n*c.n,intersecting_pairs=usable,
                numerical_margin_m=1e-8,nested=True)

def check_point(raw,theta,obs,q):
    s=sum((i+1)*v/10 for i,v in enumerate(obs))
    count=0
    def inside(a,p):
        return R(float(p[0]))<=a and R(float(p[1]))>=a
    for box in raw['boxes']:
        if not all(inside(R(t),box[k]) for t,k in zip(theta,['z','T'])):continue
        assert all(inside(x,y) for x,y in zip(obs,box['mu']))
        assert inside(q,box['q']) and inside(s,box['score'])
        for k,bar in zip(raw['slopes'],box['residual']):
            assert inside(q-R(k)*s,bar)
        count+=1
    assert count>0
    return float(s),count

def verify_points(raw,c,a,b):
    cutoff=quantile(R('.05'))+quantile(R('.10'))
    out=dict(kappa=float(cutoff),paths=PATHS,checks=0)
    for label,theta in PAIR.items():
        rows=[];center=[]
        for pi,path in enumerate(PATHS):
            d=[roll(t,path) for t in theta]
            ms,q,h,p=zip(*d)
            if pi==4:
                for t,m,r,g,gt in zip(theta,ms,q,h,p):
                    s,n=check_point(raw,t,m,r)
                    out['checks']+=n
                    center.append(dict(theta=t,mu=list(map(float,m)),neutral_gap=float(g),
                                branch_gap=float(gt),**c.check(s,float(r),(a,b))))
            if label=='convex':
                mix=[R('.46')*x+R('.54')*y for x,y in zip(ms[0],ms[2])]
                D=dist(ms[1],mix);contrast=q[1]-q[0].max(q[2])
                assert D<cutoff and contrast>R('.32')
            else:
                D=dist(ms[0],ms[1]);contrast=q[1]-q[0]
                assert D<cutoff
                if label=='alias':
                    assert D<R('.063') and cdf(D-quantile(R('.05')))<R('.05685')
                if label=='hard':
                    assert contrast>R('.19958')
                    if pi==4:assert contrast>R('.20087')
            rows.append(dict(path=path,D=float(D),contrast_m=float(contrast),q=list(map(float,q)),
                     upper_power=float(cdf(D-quantile(R('.05'))))))
        out[label]=dict(Dmax=max(r['D'] for r in rows),max_power=max(r['upper_power'] for r in rows),
                        reference_gap_m=rows[4]['contrast_m'],path_min_gap_m=min(r['contrast_m'] for r in rows),
                        center=center,paths=rows)
    return out

def run():
    raw,c,a,b=configs()
    out=dict(audit=verify_upper(c,a,b),**verify_points(raw,c,a,b))
    print(out['audit'])
    print('K',out['kappa'],'center containment checks',out['checks'])
    for k in PAIR:
        print(k,{t:round(v,7) for t,v in out[k].items() if isinstance(v,float)})
    Path("results/audit.json").write_text(json.dumps(out,indent=2)+'\n')
if __name__=="__main__":run()
