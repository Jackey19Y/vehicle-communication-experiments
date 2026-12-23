"""Recompute the two directions of feedback from exported observations."""
import csv
from itertools import combinations
import json
import math
from pathlib import Path
import sys

import numpy as np
from joint import VRU, box, CROSS, reference, sim, signal_colors


def load(folder):
    data = {}
    with (folder/'frames.csv').open() as f:
        for row in csv.DictReader(f):
            t = round(float(row['clock'])*20)
            data.setdefault(t,{})[int(row['id'])] = row
    assert sorted(data) == list(range(2,181))
    return data


def state(row):
    return np.array([float(row[k]) for k in ('x','y','h','v','w','l')])


def inspect(folder, data):
    frames = {t: {k:state(v) for k,v in d.items()} for t,d in data.items()}
    plans = json.loads((folder/'flow.json').read_text())
    blocks = json.loads((folder/'smart.json').read_text())
    assert len(plans)==35 and len(blocks)==(14 if folder.name=='joint' else 0)
    for t,b in zip(range(40,180,10),blocks):
        assert b['clock']==t/20 and b['ids'][:4]==[0,*VRU]
        for i,k in enumerate((0,*VRU)):
            np.testing.assert_allclose(b['history'][i], [frames[j][k] for j in range(t-20,t+1,2)])
        for i,k in enumerate(VRU):
            np.testing.assert_allclose(b['xy'][i], [frames[j][k][:2] for j in range(t+2,t+11,2)], atol=.002,rtol=0)
    for t,p in zip(range(42,180,4),plans):
        assert p['clock']==t/20
        x,y,h = frames[t][0][:3]
        c,s = math.cos(h),math.sin(h)
        for i,k in enumerate(VRU):
            nb = np.array(p['vru_inputs'][i])
            world = (nb[:,:2]-[1.5,0]) @ [[c,s],[-s,c]] + [x,y]
            np.testing.assert_allclose(world,[frames[j][k][:2] for j in range(t-40,t+1,2)],atol=.002,rtol=0)
            assert np.all(nb[:,9+(k==2401)]==1)
    overlap = {f'{a}-{b}':0 for a,b in combinations(VRU,2)}
    for t,d in frames.items():
        if t%2==0 and (not blocks or t<=40):
            for k in VRU:
                np.testing.assert_allclose(d[k][:2], reference(k,t//2)[:2], atol=.002,rtol=0)
        bodies = {k:box(a) for k,a in d.items()}
        for k in VRU:
            assert abs(bodies[k].distance(bodies[0])-float(data[t][k]['gap']))<1e-5
        for a,b in combinations(VRU,2):
            if t>40 and bodies[a].intersects(bodies[b]):
                overlap[f'{a}-{b}']+=1
    metrics = dict(flow=len(plans),smart=len(blocks),
        end_speed_mps=frames[180][0][3],min_crosswalk_gap_m=min(box(d[0]).distance(CROSS) for d in frames.values()),
        min_ego_gap_m={k:min(float(row[k]['gap']) for row in data.values()) for k in VRU},
        ego_contact_frames=sum(bool(row[0]['contact']) for row in data.values()),
        offroad_frames=sum(int(row[0]['offroad']) for row in data.values()),vru_overlap_frames_after_2s=overlap)
    print(folder,metrics)
    return metrics


def verify(out):
    pair = {g:load(out/g) for g in ('reference','joint')}
    assert (out/'reference/background.csv').read_bytes()==(out/'joint/background.csv').read_bytes()
    for t in range(2,41):
        assert pair['reference'][t]==pair['joint'][t]
    metrics = {g:inspect(out/g,d) for g,d in pair.items()}
    metrics['route_449_red_plans'] = sum(signal_colors(sim.rec,t/20).get(449)==2 for t in range(42,180,4))
    (out/'verification.json').write_text(json.dumps(metrics,indent=2)+'\n')


if __name__=='__main__':
    for directory in sys.argv[1:]:
        verify(Path(directory))
