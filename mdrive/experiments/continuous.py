"""One deterministic interval calculation for one scene and one fixed prefix.
No fitted prior, no trial sampling. Driver rectangle includes the omitted
controller that breaks the discrete claim. Run with python-flint installed.
"""
from src.gradient import centered
from src.continuum import Cover
from pathlib import Path
import json
import numpy as np
from experiments.sanity import types
from src.library import lower

def run():
    slopes=[-.75,-.5,-.25,0.,.25,.5,.75,1.]
    nz,nt=40,10
    rows=centered(nz=nz,nt=nt,strips=slopes)
    out=dict(slopes=slopes,boxes=rows,grid=[nz,nt])
    c=Cover(rows,slopes)
    d=json.loads(Path('results/controls.json').read_text())[-1]
    assert d['gap0']==65 and d['v0']==16
    # Sample points only as a cross-check of enclosure, not evidence of uniformity.
    extra=[(4.,1.4),(6.,1.4)]
    q=np.array(d['reference']+[a['q'] for a in d['off_grid']])
    mi=np.array(d['raw'][4]+d['held_out_means'][4])
    scores=mi@np.array([.1,.2,.3,.4])
    checks=0
    for zt,m,s,r in zip(types+extra,mi,scores,q):
        found=0
        for box in rows:
            if all(box[k][0]<=a<=box[k][1] for k,a in zip(['z','T'],zt)):
                assert box['q'][0]<=r<=box['q'][1]
                assert np.all(np.array(box['mu'])[:,0]<=m) and np.all(m<=np.array(box['mu'])[:,1])
                assert box['score'][0]<=s<=box['score'][1]
                for k,(l,h) in zip(slopes,box['residual']):assert l<=r-k*s<=h
                found+=1
        assert found>0
        checks+=found
    lb,ix,sep=lower(mi[None,:,:]/.1,q)
    summary=dict(nboxes=len(rows),test_containments=checks,global_low=c.minimum,
                 global_high=float(c.q[:,1].max()),slack=c.guaranteed(),safety_radius=c.safety,
                 accuracy_radius=c.accuracy,sd=c.sd,lower_8=lb,lower_pair=ix,pair_D=sep,
                 cases=[c.heldout_check(s,r) for s,r in zip(scores,q)])
    print(json.dumps(summary,indent=2))
    out['summary']=summary
    Path('results/continuous.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
    Path('results/continuous_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':run()
