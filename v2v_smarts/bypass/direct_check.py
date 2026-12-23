"""Verify the complete path from recorded network outputs to SMARTS Direct actions."""
from check import read,frames,shape,out,roles
import numpy as np
import csv,json,sys

def audit(case):
    state=frames(case)
    raw=np.load(out/(case+'_raw.npz'))
    offset=0 if case=='centre' else 1.5
    stride=2 if case.startswith("fast") else 4
    assert len(raw.files)==len(range(40,178,stride))
    plans={(int(p['tick']),p['role']):p for p in read(case,'plans')}
    assert len(plans)==3*len(raw.files)
    for (t,k),p in plans.items():
        path=raw[str(t)][roles.index(k)].copy()
        assert path.shape==(80,4) and np.isfinite(path).all()
        angle=np.arctan2(path[:,3],path[:,2])
        path[:,0]+=offset*(np.cos(angle)-1)
        path[:,1]+=offset*np.sin(angle)
        assert np.array_equal(path,np.array(json.loads(p['path'])))
        assert p['route_left']=='False'
        v=float(state[t,k]['v'])
        ts=np.arange(1,11)/10
        a=np.clip(2*(ts**2@(path[:10,0]-v*ts))/(ts**4).sum(),-6,2)
        x,y=map(float,path[8,:2])
        omega=np.clip(2*v*y/max(4,x*x+y*y),-.38,.38)
        assert np.allclose([a,omega],[float(p['a']),float(p['omega'])],atol=1e-6)
        for step in range(t,min(t+stride,178)):
            r=state[step,k]
            if r['source']=='contact':continue
            assert r['source']=='Flow'
            speed=float(r['v'])
            assert np.isclose(float(r['a']),np.clip(a,-20*speed,20*(20-speed)),atol=1e-6)
            assert r['omega']==p['omega']
    for k in roles:
        f=[state[t,k] for t in range(179)]
        hit=next((r for r in f if r['contacts']),{})
        gap=min(shape(f[t]).distance(shape(state[t,car])) for t in range(59,179) for car in 'DE')
        passed=next((f[t]['clock'] for t in range(59,179) if
            shape(f[t]).bounds[2]<min(shape(state[t,j]).bounds[0] for j in 'DE')),None)
        shift=max((float(r['lateral']) for r in f),key=abs)
        yield dict(case=case,role=k,contact=hit.get('contacts',''),time_s=hit.get('clock',''),
            hit_mps=round(float(hit['v']),3) if hit else '',min_DE_gap=round(gap,3),
            max_signed_shift=round(shift,3),clear_s=passed or '',end_speed=round(float(f[-1]['v']),3),
            offroad=sum(int(r['offroad']) for r in f))
cases=sorted(p.name[:-8] for p in out.glob('*_raw.npz'))
data=[r for c in cases for r in audit(c)]
with (out/'direct_metrics.csv').open('w',newline='') as h:
    w=csv.DictWriter(h,fieldnames=data[0])
    w.writeheader();w.writerows(data)
for r in data:
    if r['case'].split('_')[0]=='direct':
        assert not r['contact'] and r['offroad']==0,r
print('Verified',len(cases),'cases and',sum(207 if c.startswith('fast') else 105 for c in cases),'network paths.')
