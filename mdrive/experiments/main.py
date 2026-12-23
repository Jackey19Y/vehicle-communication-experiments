"""One 2-D enclosure, 120 cells, one fixed 2 s prefix and one paired 2 s query.
Analytic bounds, no repeated trials. The full exercise includes recomputing
the enclosures (no cached predictions). The external verifier uses the output.
"""
import json
from pathlib import Path
from src.quadratic import model
from src.certificate import Design,GRID
import numpy as np

def run():
    slopes=[j/40 for j in range(-60,41)]
    rows=model(24,5,slopes)
    c=Design(rows,slopes)
    optimized,allocation=c.solve()
    w,indices=c.simple_bound(allocation)
    center=np.full(c.n,GRID.index(.5),dtype=int)
    sym=c.simple_bound((center,center))[0]
    summary=dict(grid=[24,5],n_boxes=c.n,noise_mps=.1,sd_score=c.sd,alpha=c.alpha,beta=c.beta,
           allocations=list(GRID),simple_bound_m=w,worst_boxes=list(indices),relaxation_m=optimized,
           equal_tails_m=sym,no_measurements_upper_m=c.maximum-c.minimum,
           min_bound_m=c.minimum,max_bound_m=c.maximum,alpha_indices=allocation[0].tolist(),
           beta_indices=allocation[1].tolist())
    assert w<.20945 and w<=sym
    out=dict(summary=summary,slopes=slopes,boxes=rows)
    Path('results/paired.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
    print('Fixed central prefix, continuum in zeta x T. Uniform upper widths in m.')
    print({k:summary[k] for k in ['n_boxes','simple_bound_m','equal_tails_m','no_measurements_upper_m']})
if __name__=='__main__':run()
