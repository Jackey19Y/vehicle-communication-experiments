"""Matched green-light trials on the Waymo north approach."""
import argparse
import itertools
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from tempfile import TemporaryDirectory
from contextlib import closing

import numpy as np
import torch

from joint import sim, Traffic, ROOT, ORIGIN, ROUTE, CROSS, box, math
from smarts_adapter import Geometry, actors, anchor, waymo_map, infer, centers, track
import scenarios as sc

SEEDS = (7,21,42,73,123)
GREEN = {i:0 for i in ROUTE}
GEOM = Geometry()
DT = .05


def advance(state, t):
    x,y,h,v,w,l = state
    return (x+t*v*math.cos(h),y+t*v*math.sin(h),h,v,w,l)


def pedestrian(x,y=0.,v=1.4):
    return (* (ORIGIN+[x,y]),math.pi,v,.6,.6)


def s1(group,v,d):
    if group=='A':
        return {}, ()
    if group=='B':
        return {2313:pedestrian(24,0,0)}, ()
    return {2313:pedestrian(1.4*d/v)}, ((2313,) if group=='D' else ())


def smart_step(truth, targets, noise, signals):
    xy,yaw,ids,states,tokens = traffic.plan(truth[-11:],0,noise,targets,signals)
    pending = [{} for _ in range(10)]
    for i,k in enumerate(targets):
        prev = truth[-1][k]
        for j,pt in enumerate(xy[i]):
            h = float(yaw[i,j])
            v = float(np.linalg.norm(pt-prev[:2])*10)
            half = prev[2]+math.remainder(h-prev[2],2*math.pi)/2
            pending[2*j][k] = (*((pt+prev[:2])/2),half,(v+prev[3])/2,*prev[4:])
            prev = (*pt,h,v,*prev[4:])
            pending[2*j+1][k] = prev
    return pending,tokens


def control(past,types,road,lights,noise):
    features,ids = actors(past[-21:],types,GEOM)
    features.update(road.encode(*anchor(past[-1][0],GEOM),lights))
    path = centers(infer(model,[features],noise,False),GEOM)[0]
    return track(path,past[-1][0][3]),ids


def init():
    global traffic, model, road, turn
    model = sim.load()
    torch.set_num_threads(1)
    traffic = Traffic(sim.rec)
    road = waymo_map(sim.rec,ROUTE)
    turn = waymo_map(sim.rec,sc.TURN)
    traffic.types.update({100:0,101:0})


def run_case(case, history, *, interaction=None):
    group,v,d,seed = case[:4]
    name,delay,loss,reach = case[4:] or ('S1',0,0,80)
    sensor = sc.Sensors(group,seed,delay,loss,reach)
    if interaction is not None:
        initial = interaction.initial()
        targets = tuple(initial)
    elif name=='S1':
        initial,targets = s1(group,v,d)
    else:
        initial = {} if group=='A' else sc.setup(name,v,d)
        targets = tuple(k for k in initial if k!=100) if group in sc.LINKS else ()
    turning = name=='S5'
    start = ORIGIN + [-10 if turning else 0,d]
    lights = {k:0 for k in sc.TURN} if turning else GREEN
    env,scene = sim.setup(history,{'F1':(start,-math.pi/2,float(v))})
    with closing(env):
        obs,_ = env.reset(seed=42,options={'scenario':scene})
        ego = sim.vec(obs['F1'].ego_vehicle_state)
        assert np.linalg.norm(start-ego[:2])<.01 and abs(ego[3]-v)<.01
        truth,past,rows,plans,blocks = [],[],[],[],[]
        other = initial.copy()
        for tick in range(-40,201):
            t = tick*DT
            if tick<0:
                if tick%2: continue
                own = advance(ego,t)
                traffic_now = {k:advance(s,t) for k,s in initial.items()}
            else:
                own = sim.vec(obs['F1'].ego_vehicle_state)
                traffic_now = other.copy()
            if tick%2==0:
                truth.append({0:own,**traffic_now})
                past.append((own,sensor.sense(tick,own,traffic_now)))
            if tick<0: continue
            car = box(own)
            gaps = {k:car.distance(box(s)) for k,s in other.items()}
            gap = min(gaps.values(),default=None)
            status = ''
            if gap==0: status='hit'
            elif obs['F1'].events.off_road: status='offroad'
            elif turning and car.bounds[2] < -7809.7: status='clear'
            elif not turning and car.bounds[3]<CROSS.bounds[1]: status='clear'
            elif tick==200: status='timeout'
            if not status and targets and tick%10==0:
                if interaction is None:
                    pending,tokens = smart_step(truth,targets,seed+10000+tick//10,lights)
                else:
                    pending,tokens = interaction.step(traffic,truth[-11:],tick,seed+10000+tick//10)
                blocks.append([tick,tokens])
            if not status and tick%4==0:
                action,ids = control(past,sc.TYPES,turn if turning else road,lights,seed+tick//4)
                plans.append([tick,ids,*action])
            a,w = (0.,0.) if status else action
            a = max(-20*own[3],min(a,20*(20-own[3])))
            rows.append(dict(tick=tick,ego=own,others=other.copy(),gap=gap,a=a,w=w,seen=sensor.sources))
            if status: break
            obs,_,done,trunc,_ = env.step({'F1':(a,w)})
            assert not any(done.values()) and not any(trunc.values())
            for k in other:
                other[k] = pending[tick%10][k] if k in targets else advance(initial[k],(tick+1)*DT)
    return dict(case=case,status=status,frames=rows,plans=plans,blocks=blocks,packets=sensor.log)


def worker(item):
    root,case = item
    path = root/('_'.join(map(str,case))+'.json')
    with TemporaryDirectory(dir=root) as tmp:
        history = sim.prepare(sim.Path(tmp),replace=[t.id for t in sim.rec.tracks])
        result = run_case(case,history)
    path.with_suffix('.tmp').write_text(json.dumps(result,allow_nan=False))
    path.with_suffix('.tmp').replace(path)
    return path.stem,result['status'],len(result['plans']),len(result['blocks'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['pilot','s1','extra','links','turn'])
    parser.add_argument('--jobs',type=int,default=1)
    args = parser.parse_args()
    out = ROOT/'results_vru'/(args.mode+'_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    out.mkdir(parents=True)
    cases = list(itertools.product('ABCD',[12],[30],[42])) if args.mode=='pilot' else list(
        itertools.product('ABCD',[8,12,16],[20,30,40,50],SEEDS))
    if args.mode=='extra':
        cases = [(g,8 if n=='S5' else 12,30,s,n,0,0,80)
                 for s in (42,7,21,73,123) for n in ('S2','S3','S4','S5','S6') for g in 'BC']
    if args.mode=='links':
        cases = [(g,12,30,s,'S4',delay,loss,reach) for s in SEEDS for g in 'CDEF'
                 for delay,loss,reach in [(0,0,80),(50,.1,50),(100,.1,30),(200,.3,30)]]
    if args.mode=='turn':
        cases = [('A',8,30,s,'S5',0,0,80) for s in SEEDS]
    print(out,len(cases))
    before=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.jobs,initializer=init) as pool:
        for i,result in enumerate(pool.map(worker,[(out,c) for c in cases]),1):
            if i<=5 or i%10==0 or i==len(cases):
                print(i,result,round(time.monotonic()-before,1))


if __name__=='__main__':
    main()
