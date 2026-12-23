"""Independent audit of the exported paired trials. SI units throughout."""
import itertools
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from shapely.geometry import box as rectangle
from joint import ORIGIN, box, CROSS
from scenarios import Sensors, TYPES, setup, LINKS
from study_run import advance


def basis(a):
    c,s = np.cos(a[:,2]),np.sin(a[:,2])
    return np.stack([np.stack([c,s],1),np.stack([-s,c],1)],1)


def ttc(a,b):
    # Swept separating-axis test, assuming fixed orientation and velocity.
    A,B = basis(a),basis(b)
    axes = np.concatenate([A,B],axis=1)
    def proj(x):
        return np.einsum('nki,ni->nk',axes,x)
    def extent(frame,states):
        projected = np.abs(axes @ frame.transpose(0,2,1))
        return np.einsum('nki,ni->nk',projected,states[:,[5,4]]/2)
    r = extent(A,a)+extent(B,b)
    delta = proj(a[:,:2]-b[:,:2])
    v = proj(A[:,0]*a[:,3:4]-B[:,0]*b[:,3:4])
    stationary = abs(v)<1e-8
    v[stationary] = 1
    t1,t2 = (-r-delta)/v,(r-delta)/v
    enter = np.maximum(0,np.where(stationary,-np.inf,np.minimum(t1,t2)).max(1))
    leave = np.where(stationary,np.inf,np.maximum(t1,t2)).min(1)
    valid = (enter<=leave)&~(stationary&(abs(delta)>r)).any(1)
    return float(enter[valid].min()) if valid.any() else None


def first(flags):
    ticks = np.flatnonzero(flags)
    return ticks[0]/20 if len(ticks) else None


def metrics(path):
    run = json.loads(path.read_text())
    case = run['case']
    group,v,d,seed = case[:4]
    scenario,delay,loss,reach = case[4:] or ('S1',0,0,80)
    fs = run['frames']
    ego = np.array([f['ego'] for f in fs])
    assert [f['tick'] for f in fs]==list(range(len(fs)))
    assert [p[0] for p in run['plans']]==list(range(0,len(fs)-1,4))
    assert np.isfinite(ego).all() and abs(ego[0,3]-v)<.01 and abs(ego[0,1]-ORIGIN[1]-d)<.01
    accel = np.array([f['a'] for f in fs[:-1]])
    np.testing.assert_allclose(np.diff(ego[:,3]),accel/20,atol=.0001)
    assert np.all((accel>=-6.001)&(accel<=2.001))
    targets = {int(k):np.array([f['others'][k] for f in fs]) for k in fs[0]['others']}
    bodies = [box(e) for e in ego]
    shapes = {k:[box(s) for s in states] for k,states in targets.items()}
    gaps = {k:np.array([p.distance(q) for p,q in zip(bodies,b)]) for k,b in shapes.items()}
    if gaps:
        np.testing.assert_allclose(np.min(list(gaps.values()),axis=0),[f['gap'] for f in fs],atol=1e-6)
    best = min((g.min() for g in gaps.values()),default=None)
    assert (best==0)==(run['status']=='hit')
    if run['status']=='clear':
        assert bodies[-1].bounds[2]<-7809.7 if scenario=='S5' else bodies[-1].bounds[3]<CROSS.bounds[1]
    if run['status']=='timeout':
        assert len(fs)==201
    if scenario=='S4':
        sensor = Sensors(group,seed,delay,loss,reach)
        initial = setup(scenario,v,d)
        for tick in range(-40,0,2):
            sensor.sense(tick,advance(ego[0],tick*.05),
                         {k:advance(s,tick*.05) for k,s in initial.items()})
        for tick in range(0,len(fs),2):
            sensor.sense(tick,ego[tick],{k:a[tick] for k,a in targets.items()})
            assert fs[tick]['seen']=={str(k):s for k,s in sensor.sources.items()}
        assert len(sensor.log)==len(run['packets'])
        for (link,sent,arrived,ok,p),packet in zip(run['packets'],sensor.log):
            assert arrived-sent==delay//50 and link in LINKS.get(group,())
            assert [link,sent,arrived,ok]==packet[:4]
            np.testing.assert_allclose(p,packet[4])
        for tick,ids,*_ in run['plans']:
            seen = fs[tick]['seen']
            assert set(ids)==set(map(int,seen))
            if seen.get('2313') in ('v2v','v2i'):
                assert any(ok and link==seen['2313'] and received<=tick<=sent+6
                           for link,sent,received,ok,_ in run['packets'])
    vulnerable = [k for k in targets if TYPES[k]!=1]
    pet = None
    if scenario in ('S1','S3','S4') and vulnerable:
        zone = rectangle(*(ORIGIN-1),*(ORIGIN+1))
        times = [np.flatnonzero([b.intersects(zone) for b in seq]) for seq in (bodies,shapes[vulnerable[0]])]
        if all(len(a) for a in times):
            a,b = times
            pet = max(0,a[0]-b[-1],b[0]-a[-1])/20
    overlap = sum(any(shapes[a][j].intersects(shapes[b][j]) for a,b in itertools.combinations(targets,2))
                  for j in range(len(fs)))
    hits = [p[0] for p in run['plans'] if any(k in p[1] for k in vulnerable)]
    times = [ttc(ego,a) for a in targets.values()]
    return dict(file=path.name,scenario=scenario,group=group,v=v,d=d,seed=seed,delay=delay,loss=loss,reach=reach,
        outcome=run['status'],contact=int(best==0),duration=(len(fs)-1)/20,clear_s=(len(fs)-1)/20 if run['status']=='clear' else None,
        brake_s=first(accel<=-.5),observed_s=min(hits)/20 if hits else None,stop_s=np.count_nonzero(ego[:-1,3]<.2)/20,
        peak_decel=max(0,-accel.min()),peak_jerk=np.max(np.abs(np.diff(accel)))*20,
        mean_v=ego[:-1,3].mean(),min_gap=best,vru_gap=min((gaps[k].min() for k in vulnerable),default=None),
        ttc=min((x for x in times if x is not None),default=None),pet=pet,
        overlap_frames=overlap,packets=len(run.get('packets',[])),flow=len(run['plans']),smart=len(run['blocks']))


def summarize(folder):
    df = pd.DataFrame([metrics(p) for p in sorted(folder.glob('*.json'))])
    assert not df.duplicated(['scenario','group','v','d','seed','delay','loss','reach']).any()
    df.to_csv(folder/'metrics.csv',index=False)
    summary = df.groupby(['scenario','group','delay','loss','reach']).agg(
        n=('file','size'),hits=('contact','sum'),clear=('clear_s','count'),clear_s=('clear_s','mean'),
        min_gap=('min_gap','min'),vru_gap=('vru_gap','mean'),max_decel=('peak_decel','max'),
        observed=('observed_s','mean'),brake=('brake_s','mean'),overlaps=('overlap_frames','sum'))
    summary.to_csv(folder/'summary.csv')
    if folder.name.startswith('links_'):
        keys = ['seed','delay','loss','reach']
        paired = df[df.group!='C'].merge(df[df.group=='C'],on=keys,suffixes=('','_base'),validate='many_to_one')
        assert len(paired)==60 and len(df)==80
        paired['advance_s'] = paired.observed_s_base-paired.observed_s
        paired['brake_advance_s'] = paired.brake_s_base-paired.brake_s
        paired['vru_gap_gain_m'] = paired.vru_gap-paired.vru_gap_base
        paired[keys+['group','advance_s','brake_advance_s','vru_gap_gain_m','outcome','outcome_base']].to_csv(
            folder/'paired.csv',index=False)
    if folder.name.startswith('s1_'):
        assert len(df)==240
        assert (df.groupby(['group','v','d']).size()==5).all()
        df.groupby(['group','v','d','outcome']).size().unstack(fill_value=0).to_csv(folder/'by_condition.csv')
    print(folder,summary.round(3).to_string())


if __name__=='__main__':
    for folder in sys.argv[1:]:
        summarize(Path(folder))
