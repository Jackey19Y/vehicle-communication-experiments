"""One-sided Gaussian confidence limits on a signed space-gain parameter.
Small stress tests for the timing of public information, bias and noise.
"""
import json
from math import sqrt
from pathlib import Path
from src.game import Node
from src.credit import Reading,masked,optimum,information,GapBound,cutoffs

def game(budget,order='before',sd=.04,uncert=.02):
    # Illustrative scalar gap proxies (m); 2 slots, exactly one masked.
    # Bounds include a per-mean error, a quiet cap .02 or a masked cap .55.
    end=Node()
    def emit(a,t,mask):
        if not a:
            return Reading(0.,0.,.65,sd)
        return masked(1.,.05,.01,.55 if mask==t else .02,sd,uncert)
    def choices(remaining):
        return (0,1) if remaining else (0,)
    def second(first,mask):
        return Node('ego',tuple((b,emit(b,1,mask),end) for b in choices(budget-first)))
    def observed(m):
        return Node('ego',tuple((a,emit(a,0,m),second(a,m)) for a in choices(budget)))
    if order=='before':
        return Node('context',tuple((m,None,observed(m)) for m in [0,1]))
    if order!='after':raise ValueError
    return Node('ego',tuple((a,None,Node('context',tuple(
        (m,emit(a,0,m),second(a,m)) for m in [0,1]))) for a in choices(budget)))

def run():
    out={'K':sum(cutoffs())}
    for order in ['before','after']:
        for k in [0,1,2]:
            root=game(k,order)
            delta,pi=optimum(root,0.,.6)
            out[order+str(k)]=dict(delta=delta,value=information(root,delta)[0],
                subg=optimum(root,0.,.6,noise='subgaussian')[0])
    out["sensitivity"]=[dict(sd=s,e=b,slack=optimum(game(1,sd=s,uncert=b),0.,.6)[0])
                        for s,b in [(.02,.02),(.04,.02),(.08,.02),(.04,.08)]]
    # A variable-length example. The context can select the final sensor
    # on the basis of previous readings. All probabilities below are analytic.
    K=sum(cutoffs())
    r=Reading(1.,.06,.04,.05)
    r2=Reading(1.,.06,.04,.025)
    terminal=Node()
    root=Node('ego',(('first',r,Node('context',(('weak',r,terminal),('strong',r2,terminal)))),))
    delta,_=optimum(root,0.,.6)
    assert abs(delta-(.1+K*.05/sqrt(2)))<1e-12
    # Numerical roundoff at an exactly binding path is avoided by a tiny
    # upward nudge; the test never spends more than K squared.
    values=[]
    for x,b in [(.32,r2),(.24,r)]:
        g=GapBound(delta+1e-12,0.,.6); w1=g.weight(r);g.update(x)
        w2=g.weight(b);g.update(.35);assert g.complete
        values.append(dict(Y=[x,.35],second_sd=b.sd,weights=[w1,w2],L=g.estimate()))
    out['adaptive']=dict(delta=delta,readings=values)
    print(json.dumps(out,indent=2))
    Path("results/credit.json").write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':run()
