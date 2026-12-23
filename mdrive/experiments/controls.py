"""Small development controls to detect vacuity, timing gain and off-library failure.
See report for the deliberately different settings. No traffic controller or training.
"""
import json
import numpy as np
from pathlib import Path
from experiments.sanity import paths,types,trial
from src.library import evaluate,finite,lower
from src.bound import N

def library(g,v,zs=types):
    mu=[];q=[];qall=[]
    for p in paths:
        rows=[];scores=[]
        for z in zs:
            a,s0,_=trial(g,v,z,p,False)
            b,s1,_=trial(g,v,z,p,True)
            assert a==b
            rows.append(a);scores.append(s0-s1)
        qall.append(scores)
        if p==(0.,0.):q=scores
        mu.append(rows)
    return np.array(mu),np.array(q),np.array(qall)

def check_shift(s,means,q,extra_m,extra_q):
    # lower bound on P(over-credit) from any single dangerous rejection
    # when all other library values are above the new q, or via a union
    # bound over failed rejections if more than one is low.
    j=s['path_finite']
    rule=s['rule_finite']
    out=[]
    for a,truth in zip(extra_m[j],extra_q):
        # L>truth iff all library models with q_i<=truth are excluded.
        lo,hi=1.,1.
        for qi,test in zip(q,rule['tests']):
            if qi>truth:continue
            p=0. if test is None else N.cdf(float(a@test['w']-test['threshold']))
            lo-=1-p
            hi=min(hi,p)
        out.append(dict(q=float(truth),over_lower=max(0.,lo),over_upper=hi))
    return out

def run():
    rows=[]
    for g,v in [(51.,12.),(55.,14.),(65.,16.)]:
        m,q,c=library(g,v)
        sol=evaluate(m/.1,q)
        other=[(4.,1.4),(6.,1.4)]
        ex,r,_=library(g,v,other)
        hard=check_shift(sol,m/.1,q,ex/.1,r)
        drift=float(np.abs(c-q).max())
        sol.update(gap0=g,v0=v,reference=q.tolist(),drift=drift,
                   centered_policy=finite(m[4]/.1,q)['slack'],
                   just_last=finite(m[4,:,[-1]].T/.1,q)['slack'],
                   off_grid=hard,held_out_means=ex.tolist(),raw=m.tolist(),
                   shifted_prior=[finite(m[sol['path_finite']]/.1,q,rho=t)['slack'] for t in [.25,.5,1.]])
        print(g,v, 'span/lb/ub/affine/mid/last',
              np.round([sol[k] for k in ['span','lower','upper','affine','centered_policy','just_last']],4),
              'delay drift',round(drift,5),'off-grid',hard)
        rows.append(sol)
    Path('results/controls.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':run()
