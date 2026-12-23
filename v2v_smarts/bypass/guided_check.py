"""Audit decoder intervention, applied control and footprints using recorded SMARTS poses."""
from check import out,roles,read,frames,shape
import csv,sys,json,math
import numpy as np
from collections import defaultdict

suite=('guided','brake','only','baseline','guided_7','guided_21','guided_73','guided_123')
def results(case):
    rows=frames(case)
    plans={(int(r['tick']),r['role']):r for r in read(case,'plans')}
    actions={(int(r['tick']),r['role']):r for r in read(case,'guard')}
    assert len(plans)==105 and len(actions)==417
    events=(out/(case+'_events.log')).read_text().splitlines()
    assert '3.05 D+E' in events
    odesteps=defaultdict(list)
    if (out/(case+'_ode.csv')).exists():
        for row in read(case,'ode'):
            odesteps[int(row['tick']),row['role']].append(float(row['time']))
        for key,times in odesteps.items():
            assert np.allclose(times,np.arange(8)/8)
    nearby=defaultdict(list)
    for b in read(case,'background'):nearby[int(b['tick'])].append(b)
    for key,p in plans.items():
        t,k=key
        assert (key in odesteps)==(actions[key]['state']=='guided')
        path=np.array(json.loads(p['path']))
        assert np.isfinite(path).all() and path.shape==(80,4)
        ts=np.arange(1,11)*.1
        v=float(rows[key]['v'])
        a=np.clip(2*(ts**2@(path[:10,0]-ts*v))/(ts**4).sum(),-6,2)
        x,y=path[8,:2]
        yaw=np.clip(2*v*y/max(4,x*x+y*y),-.38,.38)
        assert np.allclose([a,yaw],[float(p['a']),float(p['omega'])],atol=1e-6)
    for k in roles:
        f=[rows[t,k] for t in range(179)]
        for t in range(40,178):
            p=plans[t//4*4,k]
            r=f[t]
            if r['source']=='contact':continue
            g=actions[t,k]
            assert r['source'] in ('guided','waiting','Flow','brake')
            assert float(p['omega'])==float(r['omega'])
            assert float(p['a'])==float(g['requested'])
            assert np.isclose(float(r['a']),float(g['applied']))
            assert np.isclose(float(r['a']),max(-20*float(r['v']),min(float(p['a']),float(g['cap']))))
        first=next((r for r in f if r['contacts']),{})
        gap=float('inf');other=(float('inf'),'',0)
        passed=None
        for t,r in enumerate(f):
            body=shape(r)
            if t>=59:
                blocks=[shape(rows[t,j]) for j in 'DE']
                gap=min(gap,*(body.distance(b) for b in blocks))
                if not passed and body.bounds[2]<min(b.bounds[0] for b in blocks):
                    passed=r
            for b in nearby[t]+[rows[t,j] for j in roles if j!=k]:
                if math.hypot(float(b['x'])-float(r['x']),float(b['y'])-float(r['y']))>25:continue
                other=min(other,(body.distance(shape(b)),b.get('id',b.get('role')),r['clock']))
        shift=next((r for r in f if abs(float(r['lateral']))>1.65),None)
        stopped=next((r for r in f if float(r['v'])<.001),None) if not first else None
        yield dict(case=case,role=k,contact_s=first.get('clock',''),contact_v=first.get('v',''),
            direction=('left' if float(shift['lateral'])>0 else 'right') if shift else 'same',
            shift_s=shift['clock'] if shift else '',clear_s=passed['clock'] if passed else '',
            min_DE_m=round(gap,3),min_other_m=round(other[0],3),nearest=other[1],at_s=other[2],
            offroad=sum(int(r['offroad']) for r in f),stop_s=stopped['clock'] if stopped else '',
            end_speed=round(float(f[-1]['v']),3),guided_plans=sum(j==k for _,j in odesteps),
            brake_seconds=round(sum(r['source']=='brake' for r in f[40:-1])*.05,2))

if __name__=='__main__':
    cases=sys.argv[2:] or suite
    data=[r for c in cases for r in results(c)]
    with (out/'metrics.csv').open('w',newline='') as h:
        writer=csv.DictWriter(h,fieldnames=data[0])
        writer.writeheader();writer.writerows(data)
    for r in data:
        if r['case'].startswith('guided'):
            assert not r['contact_s'] and not r['offroad'] and r['min_other_m']>0 and r['min_DE_m']>0,r
            assert r['clear_s'] and (r['direction']!='same' or r['role']=='F3'),r
        if r['case']=='brake' and r['role']!='F3':
            assert r['stop_s'] and not r['contact_s'] and r['end_speed']==0,r
    print('Passed',len(data),'vehicle runs,',len(cases)*105,'plans.')
