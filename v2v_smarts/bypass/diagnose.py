"""Paired experiments in the same SMARTS scenario. No external merge decisions."""
import json,sys,os,csv
from pathlib import Path
import numpy as np
import sim as s
from datetime import datetime

base=s.HERE.parents[1]/'results_bypass'/'20261221_110704'
def capture(model,tick,inputs,neighbors,hist):
    snapshots[str(tick)]=hist['F1']
    return s.predict(model,inputs,42+tick//4)

if __name__=='__main__' and sys.argv[1]=='capture':
    out=base.parent/('audit_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    out.mkdir()
    print(out)
    snapshots={}
    history=s.prepare(out)
    s.run('crash',out,history,s.load(),capture)
    assert (base/'crash_frames.csv').read_bytes()==(out/'crash_frames.csv').read_bytes()
    (out/'inputs.json').write_text(json.dumps(snapshots))
    print('baseline matched')

types={'history-vehicle-'+str(t.id):t.object_type for t in s.rec.tracks}
def adjust(a,ids,variant):
    nb=a['neighbor_past']
    if variant in ('pad','fixed','axle'):
        for j in range(19,-1,-1):
            miss=~np.any(nb[:,j,:8],axis=1)
            nb[miss,j]=nb[miss,j+1]
    if variant in ('type','fixed','axle'):
        for i,k in enumerate(ids):
            t=types.get(k,1)
            assert t in (1,2,3)
            nb[i,nb[i,:,:8].any(axis=1),8:]=np.eye(3)[t-1]
    if variant=='axle':
        # Sensitivity only: BoxChassis has no calibrated physical axle offset.
        offset=1.2
        for arr in [nb,a['lanes'],a['routes']]:
            arr[...,0]+=offset*arr.any(axis=-1)
        past=a['ego_past']
        past[:,0]+=offset*(1-past[:,2])
        past[:,1]-=offset*past[:,3]
    return a

def recenter(p):
    ang=np.arctan2(p[...,3],p[...,2])
    p[...,0]+=1.2*(np.cos(ang)-1)
    p[...,1]+=1.2*np.sin(ang)
    return p

def ablation(variant):
    def run(model,tick,inputs,neighbors,hist):
        for a,ids in zip(inputs,neighbors):adjust(a,ids,variant)
        p=s.predict(model,inputs,42+tick//4)
        return recenter(p) if variant=='axle' else p
    return run

if __name__=='__main__' and sys.argv[1]=='closed':
    out=Path(sys.argv[2])
    model=s.load()
    for case in sys.argv[3:]:
        assert case in ('type','pad','fixed','axle')
        hist=next(p for p in os.scandir(out) if p.name=='history.shf')
        s.run(case,out,hist,model,ablation(case))

@s.torch.inference_mode()
def many(model,inputs,seed):
    d=s.NuPlanDataSample(batched=True,**{k:s.torch.from_numpy(np.stack([a[k] for a in inputs])) for k in inputs[0]})
    s.torch.manual_seed(seed)
    result=model(d,mode='inference',use_cfg=False,cfg_weight=1.)[:,0].numpy()
    assert result.shape==(len(inputs),80,4) and np.isfinite(result).all()
    return result

def geometry(p,own):
    x,y,h=own[:3]
    a,b=np.cos(h),np.sin(h)
    return np.column_stack((x+a*p[:,0]-b*p[:,1],y+b*p[:,0]+a*p[:,1],h+np.arctan2(p[:,3],p[:,2])))

def overlap(path,other):
    # Separating axes of two 3.68 x 1.47 oriented rectangles, at each 100 ms sample.
    x,y,h=path.T
    u,v,g=other[:3]
    c=np.abs(np.cos(h-g));q=np.abs(np.sin(h-g))
    dx=x-u;dy=y-v
    hit=np.ones(len(x),dtype=bool)
    for z in (h,g):
        a,b=np.cos(z),np.sin(z)
        hit &= np.abs(dx*a+dy*b)<=1.84*(1+c)+.735*q
        hit &= np.abs(dy*a-dx*b)<=.735*(1+c)+1.84*q
    return hit

def metric(p,hist):
    own,nb=hist[-1]
    path=geometry(p,own)
    hit=overlap(path,nb['D'])|overlap(path,nb['E'])
    front=nb['D'][0]-path[:,0]
    crossed=np.flatnonzero(front>3.68)
    left=0.
    if len(crossed):
        x,y,_=path[crossed[0]]
        left=s.center(-7800-x,1)-y
    return dict(hit=int(hit.any()),clear=int(len(crossed)>0 and not hit.any()),
                left_at_clear=round(left,3) if len(crossed) else '',end_x=round(float(p[-1,0]),3),
                y09=round(float(p[8,1]),3),a=round(s.track(p,own[3])[0],3))

def probe(out):
    model=s.load()
    rows=[];saved={}
    snapshots=json.loads((out/'inputs.json').read_text())
    for tick in (60,80,100,120):
        hist=snapshots[str(tick)]
        seed=9000+tick
        for variant in ('original','fixed','left','hide','ego'):
            a,ids=s.sample(hist,[2] if variant=='left' else range(3))
            assert 'D' in ids and 'E' in ids
            if variant!='original':adjust(a,ids,'fixed')
            if variant=='hide':
                for k in ['D','E']:a['neighbor_past'][ids.index(k)]=0
            if variant=='ego':
                a['ego_current'][4]=0
                a['ego_past'][:]=0
            ps=many(model,[a]*16,seed)
            saved[f'{tick}_{variant}']=ps
            delta=np.linalg.norm(ps[:,:,:2]-saved.get(f'{tick}_fixed',ps)[:,:,:2],axis=-1)
            if variant=='ego':assert np.array_equal(ps,saved[f'{tick}_fixed'])
            for i,p in enumerate(ps):
                rows.append(dict(tick=tick,variant=variant,sample=i,seed=seed,**metric(p,hist),
                    diff_fixed_m=round(float(delta[i].mean()),4) if variant!='original' else ''))
            print(tick,variant,'hits',sum(r['hit'] for r in rows[-16:]),'clear',sum(r['clear'] for r in rows[-16:]),'delta',delta.mean())
            s.write(out,'candidates',rows)
            np.savez_compressed(out/'paths.npz',**saved)
if __name__=='__main__' and sys.argv[1]=='probe':
    probe(Path(sys.argv[2]))

def conflict(p,other,margin=0.0):
    # p has shape (samples,80,3). Only extrapolate from the current observation.
    x,y,h=p.transpose(2,0,1)
    u,v,g,speed,w,l=other
    t=np.arange(1,81)*.1
    c=np.abs(np.cos(h-g));q=np.abs(np.sin(h-g))
    dx=x-u-t*speed*np.cos(g);dy=y-v-t*speed*np.sin(g)
    hit=np.ones(x.shape,dtype=bool)
    for angle,L,W,l2,w2 in ((h,1.84,.735,l/2,w/2),(g,l/2,w/2,1.84,.735)):
        a,b=np.cos(angle),np.sin(angle)
        hit &= np.abs(dx*a+dy*b)<=L+l2*c+w2*q+margin
        hit &= np.abs(dy*a-dx*b)<=W+w2*c+l2*q+margin
    return hit

def rank(ps,own,nb,cautious=False):
    paths=np.array([geometry(p,own) for p in ps])
    t=np.arange(1,81)/10
    hit=np.zeros(paths.shape[:2],bool)
    for car in nb.values():
        hit |= conflict(paths,car,.25)&(t<=(8 if car[3]<.25 else 4))
    x,y=paths[:,:,0],paths[:,:,1]
    for g,sign in ((0,1),(2,-1)):
        xy=s.LINES[g]
        hit |= sign*(y-np.interp(-x,-xy[:,0],xy[:,1]))>.85
    first=np.where(hit,t,9.).min(axis=1)
    # Prefer longer conflict-free prefixes, then progress and small steering changes.
    score=100*first+np.clip(ps[:,39,0],0,60)*.25-abs(ps[:,8,1])*2
    if cautious:
        # Prioritize avoiding a stopped object ahead. Select only; never change a path.
        blocked=np.zeros_like(hit)
        for car in nb.values():
            if car[3]>.25 or car[0]>=own[0]:continue
            blocked |= conflict(paths,car,.25)
        if blocked.any():
            danger=np.where(blocked,t,9.).min(axis=1)
            score+=2000*(danger==9)
            if danger.max()<9:
                score-=150*np.array([s.track(p,own[3])[0] for p in ps])
    return int(score.argmax()),first,score

def select(model,tick,inputs,neighbors,hist):
    for a,ids in zip(inputs,neighbors):adjust(a,ids,'fixed')
    seed=42+tick//4
    p=s.predict(model,inputs,seed)
    # Keep the standard first sample and both other vehicles' original sampling scheme.
    ps=np.concatenate((p[:1],many(model,[inputs[0]]*15,10000+tick)))
    own,nb=hist['F1'][-1]
    k,first,score=rank(ps,own,nb,cautious)
    choices.extend(dict(tick=tick,index=i,chosen=int(i==k),first_conflict_s=float(first[i]),
                        score=float(score[i])) for i in range(16))
    pool[str(tick)]=ps
    p[0]=ps[k]
    return p

if __name__=='__main__' and sys.argv[1] in ('select','cautious'):
    cautious=sys.argv[1]=='cautious'
    prefix='cautious_' if cautious else ''
    out=Path(sys.argv[2])
    hist=next(p for p in os.scandir(out) if p.name=='history.shf')
    choices=[];pool={}
    s.run(sys.argv[1],out,hist,s.load(),select)
    s.write(out,prefix+'ranking',choices)
    np.savez_compressed(out/(prefix+'pool.npz'),**pool)

def long_track(p,v):
    # Same pure pursuit and acceleration bounds; use more of the predicted trajectory.
    ts=np.arange(1,21)/10
    a=2*np.sum(ts**2*(p[:20,0]-ts*v))/np.sum(ts**4)
    x,y=p[14,:2]
    return float(np.clip(a,-6.,2.)),float(np.clip(2*v*y/max(4.,x*x+y*y),-.38,.38))

if __name__=='__main__' and sys.argv[1]=='long':
    out=Path(sys.argv[2])
    hist=next(p for p in os.scandir(out) if p.name=='history.shf')
    s.run('long',out,hist,s.load(),ablation('fixed'),long_track)
