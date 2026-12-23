"""Exact, no random samples. All settings are illustrative, not fitted."""
from src.bound import Design, power, required, bounds
import json
from pathlib import Path

T = 4
alpha, sensitivity = .05, .90
levels = [0., .65, .8, .85, .88, .9, .92, .95]
paths = [tuple(r*a for a in (.26, .82, 1., 1.)) for r in levels]
clear = (.25,)*T
early = (1.60,1.60,.25,.25)
late = tuple(reversed(early))
cases = {
    "clear": (clear,[0,1]),
    "early": (early,[0,1]),
    "late": (late,[0,1]),
    "late_no_lag": (late,[0]),
    "two_block_lag":(clear,[0,1,2]),
    "forced":((1.60,)*T,[0,1]),
}
def context(floor=clear, slope=2., bias=.05, sigma=.18):
    return Design(.8,1.6,slope,tuple(floor),(sigma,)*len(floor),(bias,)*len(floor))

def run():
    out = {"alpha":alpha,"target":sensitivity,"required_D":required(alpha,sensitivity),
           "paths":paths, "cases":{}}
    for label,(floor,lags) in cases.items():
        design=context(floor)
        idx,plan,top=bounds(design,paths,lags)
        assert abs(plan.D-top)<1e-8
        curve=[design.fixed(x,max(lags)).tpr(alpha) for x in paths]
        first=next((a for a,q in zip(levels,curve) if q>=sensitivity),None)
        out["cases"][label]=dict(floor=floor,lags=lags,best_D=top,optimal_tpr=power(top,alpha),
                                minimum_tested_peak=first,roc_by_peak=curve)
        print(f"{label:16s} D={top:.4f} optimal_TPR={power(top,alpha):.5f} first_peak={first}")
    # Nonmonotone schedules: an achievable ROC vs an adaptive oracle ceiling.
    pulse=(.92,0.,0.,0.)
    d=context()
    _,test,top=bounds(d,[pulse],[0,1])
    out["release"]=dict(path=pulse,linear=test.tpr(),oracle=power(top,alpha),
                        solver_gap=d.robust_linear(pulse,[0,1])[1]-test.D)
    print("release unknown lag",out["release"])
    out["checks"]={}
    for name,d in {
        "nominal":context(), "larger_slope":context(slope=3.5),
        "no_bias":context(bias=0.),"larger_bias":context(bias=.15),
        "noisier":context(sigma=.30),"shorter":context(clear[:3]),
    }.items():
        out["checks"][name] = d.fixed(paths[-1][:len(d.floor)],1).tpr()
    print("sensitivity",out["checks"])
    Path('results/frontier.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=="__main__":
    run()
