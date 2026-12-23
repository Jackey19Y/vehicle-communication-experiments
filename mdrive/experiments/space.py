"""Resolution (m) on the *saved* six-case sanity check. No new traffic rollouts."""
import json
from pathlib import Path
import numpy as np
from src.library import evaluate

def run():
    source=json.loads(Path("results/sanity.json").read_text())
    out=[]
    for s in source['cases']:
        m=np.array(s['means']);q=np.array(s['q_at_reference'])
        r=evaluate(m/.1,q)
        r['gap0']=s['gap'];r['v0']=s['speed']
        r['q_drift']=s['largest_q_change']
        # If targeting any actual script and drift <= eps, downshift by eps;
        # worst-case slack then increases by at most 2 eps.
        print(s['gap'],s['speed'],'span,lb,ub (cm)',*[round(100*r[k],3) for k in ['span','lower','upper']],
              'pair',r['pair'],'D',round(r['D'],5),'drift cm',round(100*r['q_drift'],4))
        out.append(r)
    Path('results/space.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':run()
