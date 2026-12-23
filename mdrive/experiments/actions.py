"""Enclose all real timings in [-.08,.08]^2, not just the original nine.
The numbers are not optimized in this script. It checks fixed witnesses
and cross-checks their enclosures against separate scalar evaluations.
"""
from src.actions import act,distance_upper
from src.pairs import R,PAIR,PATHS,roll,cdf,quantile
from pathlib import Path
import json
from src.box import pair

def run():
    cutoff=quantile(R('.05'))+quantile(R('.10'))
    out={};checks=0
    for label,theta in PAIR.items():
        curves=[act(x) for x in theta]
        for param,(m,q) in zip(theta,curves):
            for path in PATHS:
                mm,qq,_,_=roll(param,path)
                for poly,truth in zip([*m,q],[*mm,qq]):
                    u,v=(R(t)/R('.08') for t in path)
                    val=poly.c+poly.z*u+poly.t*v+poly.a*u*u+poly.b*u*v+poly.d*v*v+poly.r
                    assert val.contains(truth)
                    checks+=1
        (a,q0),(b,q1)=curves[:2]
        gap=(q1-q0).rng().lower()
        if label=='convex':
            c,q2=curves[-1]
            a=[R('.46')*x+R('.54')*y for x,y in zip(a,c)]
            gap=gap.min((q1-q2).rng().lower())
        D=distance_upper(a,b)
        assert D<cutoff
        power=cdf(D-quantile(R('.05')))
        if label=='alias':assert power<R('.0569') and gap>R('.08786')
        if label=='hard':assert gap>R('.19954') and D<R('2.92140')
        if label=='convex':assert gap>R('.32663')
        out[label]=dict(D_upper=pair(D)[1],power_upper=pair(power)[1],gap_lower_m=pair(gap)[0])
    out['containment_checks']=checks
    out['domain']=[[-.08,.08],[-.08,.08]]
    out['bounded_active_gain_actual_target_m']=.20945-.19954
    out['bounded_active_gain_reference_target_m']=.20945-.20087
    print(json.dumps(out,indent=2))
    Path('results/actions.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=="__main__":run()
