"""A tiny finite game, not a simulated driving success rate."""
from src.game import Block, Node, approach, solve, min_budget, Detector
from src.bound import power, required, N
from math import sqrt,exp,pi,log
import json
from pathlib import Path

def tree(budget=1,visible=True,peak=.95,overshoot=0.):
    # Two decision windows, exactly one obstructed. A pre-announced public
    # context denotes an upper envelope valid at the response time, not
    # the actual future brake of a logged car. The probe can be used once.
    end=Node()
    def actions(t,used):
        return [0,1] if used<budget else [0]
    def emit(a,t,mask):
        return approach(peak if a else 0.,1.6 if mask==t else .25,
                        sd=.18,bias=.05,overshoot=overshoot)
    def second(mask,first):
        return Node('ego',tuple((a,emit(a,1,mask),end) for a in actions(1,first)))
    def both(mask):
        return Node('ego',tuple((a,emit(a,0,mask),second(mask,a)) for a in actions(0,0)))
    if visible:
        return Node('context',tuple((mask,None,both(mask)) for mask in [0,1]))
    return Node('ego',tuple((a,None,Node('context',tuple(
            (mask,emit(a,0,mask),second(mask,a)) for mask in [0,1]))) for a in actions(0,0)))

def selection_error():
    # Under H0: choose to stop after an upward score or collect another
    # Gaussian score. Nominal alpha attained only with predictable cap.
    # Naive: P(Z>c) + int_{-inf}^c phi(x) Phi(x-sqrt(2)*c) dx
    from scipy.integrate import quad
    c=N.inv_cdf(.95)
    second=quad(lambda x:exp(-x*x/2)/sqrt(2*pi)*N.cdf(x-sqrt(2)*c),-12,c)[0]
    return dict(naive=.05+second,capped=.05,alpha=.05)

def run():
    alpha=.05
    need=required(alpha,.9)
    out={}
    for order in [True,False]:
        key='bound_known_before_choice' if order else 'bound_known_after_choice'
        res={}
        for k in [0,1,2]:
            root=tree(k,order)
            v,p=solve(root)
            res[str(k)]={'V':v,'best_tpr':power(sqrt(v),alpha)}
            if order and k==1:
                picks={}
                for mask,_,n in root.edges:
                    picks[str(mask)]=p[id(n)]
                res[str(k)]['first_action_by_mask']=picks
        res['first_budget_for_90pct']=min_budget(lambda k:tree(k,order),[0,1,2],need)
        out[key]=res
    out['randomized_blind_ceiling']=.5+alpha
    out['overshoot_slope_1']=power(sqrt(solve(tree(overshoot=1.))[0]),alpha)
    out['stopping']=selection_error()
    out['subgaussian_sufficient_D']=sqrt(2*log(1/alpha))+sqrt(2*log(10))
    print(json.dumps(out,indent=2))
    Path('results/timing.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':
    run()
