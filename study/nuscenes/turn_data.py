"""Past-only screening and fixed-frame resampling for SMART."""
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'trainval_audit/probe/candidates.jsonl'
OUT = ROOT / 'turn_experiment'


def yaw(q):
    w,x,y,z = q
    return math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))


def sample(history):
    # Time zero is the first observed flash, or the control scene midpoint.
    t = np.array([h['dt'] for h in history])
    assert t[-1]<=0 and t[0]<=-2 and (np.diff(t)>0).all()
    anchor = history[-1]
    theta = yaw(anchor['ego_quat'])
    c,s = np.cos(theta),np.sin(theta)
    rot = np.array([[c,-s],[s,c]])
    origin = np.array(anchor['ego_xyz'][:2])
    j = np.argmin(abs(t-t[-1]+1))
    grid = np.arange(-10,1)/10
    track = []
    for prefix in ('ego_', ''):
        pos = (np.array([h[prefix+'xyz'][:2] for h in history])-origin)@rot
        angles = np.unwrap([yaw(h[prefix+'quat'])-theta for h in history])
        speed = (pos[-1]-pos[j])/(t[-1]-t[j])
        xy = np.column_stack([np.interp(grid,t,v) for v in pos.T])
        xy += np.maximum(grid-t[-1],0)[:,None]*speed
        track.append(np.column_stack([xy,np.interp(grid,t,angles)]))
    track = np.stack(track)
    rel = track[1,:,:2]-track[0,:,:2]
    velocity = rel[-1]-rel[0]
    closest = float(np.clip(-rel[-1]@velocity/max(1e-8,velocity@velocity),0.,3.))
    gap = float(np.linalg.norm(rel[-1]+closest*velocity))
    dist = float(np.linalg.norm(rel[-1]))
    # Ego Pose is the rear axle. Use approximate body radii plus 1 m margin.
    w,l,_ = anchor['wlh']
    limit = 2.5 + min(5.,math.hypot(w,l)/2) + 1.
    keep = t[-1]>=-.65 and gap<=limit and dist-gap>=.5
    return track,rot,origin,dict(age_s=-t[-1],dist_m=dist,cpa_s=closest,
                                  cpa_m=gap,threshold_m=limit,keep=bool(keep))


def truth(item, track, rot, origin):
    future = item['future']
    assert future[0]['dt']>0 and future[-1]['dt']>=3.
    times = [0]+[f['dt'] for f in future]
    points = (np.array([f['xyz'][:2] for f in future])-origin)@rot
    points = np.vstack([track[1,-1,:2],points])
    return np.column_stack([np.interp(np.arange(1,7)*.5,times,x) for x in points.T])


def items():
    with DATA.open() as stream:
        for line in stream:
            row=json.loads(line)
            if row['label'] in ('ped','vehicle'):
                yield row


if __name__=='__main__':
    counts=Counter()
    for row in items():
        info=sample(row['history'])[-1]
        if info['keep']:
            counts[row['label'],row['signal']]+=1
    print(counts)
