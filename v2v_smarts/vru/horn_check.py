"""Validate the paired horn experiments using recorded scores and executed poses."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from joint import box, CROSS


def write(folder, name, records):
    with (folder/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def target(row):
    return next(iter(row['others'].values()))


def verify(r):
    frames=r['frames']
    c=r['config']
    delay=c['on']+c['delay']
    first=frames[c['on']]
    heard=r['horn'] and np.linalg.norm(np.subtract(first['ego'][:2],target(first)[:2]))<=c['radius']
    assert [f['tick'] for f in frames]==list(range(len(frames)))
    assert [p[0] for p in r['plans']]==list(range(0,len(frames)-1,4))
    assert all(len(p[1])==1 for p in r['plans'])
    assert [b['tick'] for b in r['choices']]==list(range(0,len(frames)-1,10))
    for b in r['choices']:
        t=b['tick']
        active=heard and delay<=t<delay+c['response']
        assert b['active']==active
        dist=np.array(b['distance'])
        bonus=c['weight']*np.clip(dist-dist.min(),0,2) if active else np.zeros_like(dist)
        np.testing.assert_allclose(b['bonus'],bonus)
        assert b['chosen']==np.argmax(bonus+b['scores'])
        assert b['raw']==np.argmax(b['scores'])
        for j,p in enumerate(b['xy'],1):
            if t+2*j<len(frames):
                np.testing.assert_allclose(target(frames[t+2*j])[:2],p,rtol=0,atol=1e-6)
    gaps=[box(f['ego']).distance(box(target(f))) for f in frames]
    np.testing.assert_allclose(gaps,[f['gap'] for f in frames])
    assert (min(gaps)==0)==(r['status']=='hit')
    if r['status']=='clear':
        assert box(frames[-1]['ego']).bounds[3]<CROSS.bounds[1]
    return dict(scene=r['scene'],light=r['light'],horn=int(r['horn']),seed=r['seed'],heard=int(heard),
        status=r['status'],duration=(len(frames)-1)/20,min_gap=min(gaps),closest_s=np.argmin(gaps)/20,
        peak_decel=max(-f['a'] for f in frames),overrides=sum(b['raw']!=b['chosen'] for b in r['choices']))


def run(folder):
    records={}
    metrics={}
    for file in sorted(folder.glob('*.json')):
        r=json.loads(file.read_text())
        key=(r['scene'],r['light'],r['seed'],int(r['horn']))
        assert key not in records
        records[key]=r
        metrics[key]=verify(r)
    pairs=[]
    for (scene,light,seed,h),r in records.items():
        if h: continue
        key=(scene,light,seed)
        a,b=metrics[key+(0,)],metrics[key+(1,)]
        horn=records[key+(1,)]
        cfg=r['config']
        cutoff=cfg['on']+cfg['delay']
        assert cfg==horn['config']
        assert r['frames'][:cutoff+1]==horn['frames'][:cutoff+1]
        assert r['choices'][cutoff//10]['scores']==horn['choices'][cutoff//10]['scores']
        pairs.append(dict(scene=scene,light=light,seed=seed,quiet=a['status'],horn=b['status'],
            gap_before=a['min_gap'],gap_after=b['min_gap'],gap_change=b['min_gap']-a['min_gap'],
            duration_change=b['duration']-a['duration'] if a['status']==b['status']=='clear' else '',
            overrides=b['overrides']))
    assert len(pairs)*2==len(records)
    write(folder,'runs.csv',list(metrics.values()))
    write(folder,'pairs.csv',pairs)
    for scene in ['cross','merge']:
        group=[p for p in pairs if p['scene']==scene]
        delta=np.array([p['gap_change'] for p in group])
        for h in (0,1):
            samples=[m for k,m in metrics.items() if k[0]==scene and k[3]==h]
            print(scene,h,len(samples),'clear,hit,offroad,timeout',
                [sum(m['status']==s for m in samples) for s in ['clear','hit','offroad','timeout']],
                'avg gap',np.mean([m['min_gap'] for m in samples]))
        print('delta mean,median,positive,negative,unchanged',delta.mean(),np.median(delta),
              sum(delta>1e-6),sum(delta< -1e-6),sum(abs(delta)<=1e-6))
    return records


if __name__=='__main__':
    run(Path(sys.argv[1]))
