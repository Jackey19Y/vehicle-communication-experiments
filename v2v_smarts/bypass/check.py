"""Verify the four runs and derive measurements from SMARTS state and recorded paths."""
import csv,json,math,sys
from pathlib import Path
from collections import Counter
from shapely.geometry import Polygon
import numpy as np

out=Path(sys.argv[1])
cases=('free','crash','route','assist')
roles=('F1','F2','F3')
def read(c,suffix):
    with (out/(c+'_'+suffix+'.csv')).open() as f:
        return list(csv.DictReader(f))
def frames(c):
    rows=read(c,'frames')
    assert len(rows)==179*5
    return {(int(r['tick']),r['role']):r for r in rows}
def shape(r):
    x,y,h=(float(r[k]) for k in ('x','y','h'))
    a,b=float(r.get('l',3.68))/2,float(r.get('w',1.47))/2
    return Polygon([(x+u*math.cos(h)-v*math.sin(h),y+u*math.sin(h)+v*math.cos(h))
                    for u,v in [(a,b),(a,-b),(-a,-b),(-a,b)]])
def inspect():
    summary=[]
    baseline=frames('free')
    for c in cases:
        f=frames(c)
        background=read(c,'background')
        assert not any(r['id'].split('-')[-1] in ('1629','1644','1645') for r in background)
        assert all(f[t,k]==baseline[t,k] for t in range(40) for k in (*roles,'D','E'))
        events=(out/(c+'_events.log')).read_text().strip().splitlines()
        if c=='free':assert not events
        else:assert '3.05 D+E' in events
        plans=read(c,'plans')
        p={(int(r['tick']),r['role']):r for r in plans}
        assert len(plans)==len(p)==105
        for (t,k),r in p.items():
            path=np.asarray(json.loads(r['path']))
            assert path.shape==(80,4) and np.isfinite(path).all()
            v=float(f[t,k]['v'])
            ts=np.arange(1,11)/10
            acc=np.clip(2*np.sum(ts**2*(path[:10,0]-v*ts))/sum(ts**4),-6,2)
            x,y=path[8,:2]
            omega=np.clip(2*v*y/max(4,x*x+y*y),-.38,.38)
            assert np.allclose([acc,omega],[float(r['a']),float(r['omega'])],atol=1e-6)
        for k in roles:
            rows=[f[t,k] for t in range(179)]
            for t in range(40,178):
                r=rows[t]
                q=p[t//4*4,k]
                if r['source']=='Flow':
                    assert r['omega']==q['omega'] and r['a']==q['a']
                elif r['source']=='assist':
                    assert c=='assist' and r['a']==q['a']
                elif r['source']=='yield':
                    assert c=='assist' and r['omega']==q['omega'] and float(r['a'])<=float(q['a'])
                else:assert r['source']=='contact' and float(r['omega'])==0
            hit=next((r for r in rows if r['contacts']),None)
            gap,when=min((shape(rows[t]).distance(shape(f[t,j])),rows[t]['clock'])
                         for j in 'DE' for t in range(59,179))
            passed=next((r['clock'] for t,r in enumerate(rows) if t>=59 and
                float(r['progress'])-float(f[t,'D']['progress'])>3.68 and
                (k=='F3' or float(r['lateral'])>1.65)),None)
            counts=Counter(r['source'] for r in rows[40:-1])
            summary.append(dict(case=c,vehicle=k,plans=35,active_plans=sum(r['active']=='True' for r in plans if r['role']==k),
                flow_steps=counts['Flow'],yield_steps=counts['yield'],assist_steps=counts['assist'],
                contact_s=hit['clock'] if hit else '',other=hit['contacts'] if hit else '',
                contact_v_mps=round(float(hit['v']),3) if hit else '',
                v_3_05=round(float(rows[59]['v']),3),v_9_00=round(float(rows[-1]['v']),3),
                min_DE_gap_m=round(gap,3),gap_at_s=when,
                max_abs_lateral_m=round(max(abs(float(r['lateral'])) for r in rows),3),
                left_cross_s=next((r['clock'] for r in rows if float(r['lateral'])>1.65),''),
                clear_D_s=passed or '',offroad_frames=sum(int(r['offroad']) for r in rows)))
        print(c,events,'median batch ms',round(np.median([float(r['batch_ms']) for r in plans]),1))
    with (out/'summary.csv').open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=summary[0])
        w.writeheader();w.writerows(summary)
    print('Verified 420 predictions and 1656 action intervals.')
if __name__=='__main__':inspect()
