"""Offline audit of predictions and executed states. No model calls."""
import csv,sys,math,json
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon
out=Path(sys.argv[1])
def read(name):
    with (out/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def write(name,rows):
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def box(x,y,h):
    a,b=math.cos(h),math.sin(h)
    return Polygon([(x+u*a-v*b,y+u*b+v*a) for u,v in [(1.84,.735),(1.84,-.735),(-1.84,-.735),(-1.84,.735)]])
def shape(r):
    return box(*[float(r[k]) for k in ('x','y','h')])
def world(p,own):
    x,y,h=own[:3]
    a,b=np.cos(h),np.sin(h)
    return [box(x+a*u-b*v,y+b*u+a*v,h+math.atan2(q,c)) for u,v,c,q in p]
snap=json.loads((out/'inputs.json').read_text())
states={(int(r['tick']),r['role']):r for r in read('crash_frames')}
pool=np.load(out/'paths.npz')
cand=read('candidates')
assert len(cand)==320
for r in cand:
    t=int(r['tick']);v=r['variant'];i=int(r['sample'])
    own,nb=snap[str(t)][-1]
    polys=world(pool[f'{t}_{v}'][i],own)
    blocks=[box(*nb[k][:3]) for k in 'DE']
    hit=any(a.intersects(b) for b in blocks for a in polys)
    assert hit==bool(int(r['hit']))
    if int(r['clear']) and v in ('fixed','original','left'):
        gap,at=min((poly.distance(shape(states[t+2*j,'F3'])),round(.1+.05*t+.1*j,2))
                   for j,poly in enumerate(polys,1) if t+2*j<=178)
        print('right candidate',t,v,i,'min gap F3 (recorded)',round(gap,3),'at',at)
for variant in ('original','fixed','left','hide','ego'):
    group=[r for r in cand if r['variant']==variant]
    assert len(group)==64
    print(variant,'DE overlap',sum(int(r['hit']) for r in group),'clear',sum(int(r['clear']) for r in group))
for t in (60,80,100,120):
    assert np.array_equal(pool[f'{t}_fixed'],pool[f'{t}_ego'])
if '--partial' in sys.argv:sys.exit()
summary=[]
for c in ('crash','type','pad','fixed','axle','long','select','cautious'):
    states={(int(r['tick']),r['role']):r for r in read(c+'_frames')}
    plans={(int(r['tick']),r['role']):r for r in read(c+'_plans')}
    assert len(states)==895 and len(plans)==105
    for role in ('F1','F2','F3'):
        f=[states[t,role] for t in range(179)]
        assert all(r['source'] in ['warmup','Flow','contact'] for r in f)
        for t in range(40,178):
            r=f[t]
            if r['source']=='Flow':
                q=plans[4*(t//4),role]
                assert r['omega']==q['omega'] and r['a']==q['a']
        contact=next((r for r in f if r['contacts']),{})
        ent=dict(case=c,role=role,hit_s=contact.get('clock',''),contact=contact.get('contacts',''),
            hit_speed=round(float(contact['v']),3) if contact else '',end_v=round(float(f[-1]['v']),3),
            min_gap_DE=round(min(shape(f[t]).distance(shape(states[t,j])) for t in range(59,179) for j in 'DE'),3),
            max_abs_lat=round(max(abs(float(r['lateral'])) for r in f),3),
            offroad=sum(int(r['offroad']) for r in f))
        summary.append(ent)
        if role=='F1': print(ent)
write('comparison',summary)
for prefix in ('','cautious_'):
    case=prefix or 'select_'
    states={(int(r['tick']),r['role']):r for r in read(case+'frames')}
    plans={(int(r['tick']),r['role']):r for r in read(case+'plans')}
    ranking=read(prefix+'ranking')
    arrays=np.load(out/(prefix+'pool.npz'))
    assert len(ranking)==560
    for t in range(40,178,4):
        chosen=[int(r['index']) for r in ranking if int(r['tick'])==t and int(r['chosen'])]
        assert len(chosen)==1
        assert np.array_equal(arrays[str(t)][chosen[0]],json.loads(plans[t,'F1']['path']))

    diagnostics=[]
    for t in range(60,178,4):
        if states[t,'F1']['contacts']:break
        r=states[t,'F1']
        own=[float(r[k]) for k in ('x','y','h')]
        obstacles=[shape(states[t,k]) for k in 'DE']
        all_paths=arrays[str(t)]
        count=0;clear=0;touch=[]
        for i,p in enumerate(all_paths):
            polys=world(p,own)
            hit=any(a.intersects(b) for b in obstacles for a in polys)
            count+=hit
            touch.append(hit)
            if not hit and min(a.centroid.x for a in polys)<float(states[t,'D']['x'])-3.68:clear+=1
        rows=[z for z in ranking if int(z['tick'])==t]
        best=next(z for z in rows if int(z['chosen']))
        diagnostics.append(dict(clock=r['clock'],speed=round(float(r['v']),3),hit_DE=count,clear_DE=clear,
            risk_free=sum(float(z['first_conflict_s'])==9 for z in rows),chosen_hit=int(touch[int(best['index'])]),
            chosen_first_warning=float(best['first_conflict_s']),chosen_acc=round(float(r['a']),3)))
    write(prefix+'diagnostics',diagnostics)

print('Checked 320 candidate box tests, 8 closed-loop runs and 70 selected paths.')
