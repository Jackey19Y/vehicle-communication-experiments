"""Paired Waymo crosswalk experiment with a single Flow-Planner ego."""
import json
import math
import sqlite3
import sys
from collections import deque
from contextlib import closing
from datetime import datetime
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "v2v_smarts/bypass"), str(ROOT / "mdrive")]
import sim
from smarts_adapter import FlowAgent, signal_colors, waymo_map
from traffic import Traffic, VRU, PREFIX, ORIGIN

ROUTE = [542, 547, 449, 392]
START = {'F1': (np.array([-7788.57, -6646.]), -math.pi/2, 8.)}
TYPES = {PREFIX + str(t.id): t.object_type for t in sim.rec.tracks}
TRACKS = {t.id: t for t in sim.rec.tracks}
CROSS = next(Polygon([(p.x, p.y) for p in f.crosswalk.polygon])
             for f in sim.rec.map_features if f.id == 590)


def box(state):
    x, y, h, _, w, length = state
    c, s = math.cos(h), math.sin(h)
    corners = np.array([[1,1], [1,-1], [-1,-1], [-1,1]]) * [length/2, w/2]
    return Polygon(corners @ [[c,s], [-s,c]] + [x,y])


def reference(k, i):
    states = TRACKS[k].states
    j = i
    while not states[j].valid:
        j -= 1
    a = states[j]
    vx, vy = a.velocity_x, a.velocity_y
    if i > 32 and k == 2401:
        # Estimate post-track velocity from the last four observed intervals.
        b = states[28]
        vx, vy = (a.center_x-b.center_x)/.4, (a.center_y-b.center_y)/.4
    dt = (i-j)*.1
    return (a.center_x+vx*dt, a.center_y+vy*dt, a.heading, math.hypot(vx, vy))


def insert(db, expected, k, i, value):
    # Input i is a 10 Hz frame number, database time is in seconds.
    prev = expected.get((k, 2*i-2))
    items = [(2*i, value)]
    if prev is not None:
        mid = (np.array(prev)+value)/2
        mid[2] = prev[2]+math.remainder(value[2]-prev[2], 2*math.pi)/2
        items.append((2*i-1, mid))
    for tick, state in items:
        x,y,h,v = map(float, state)
        expected[k,tick] = (x,y,h,v)
        db.execute('INSERT INTO Trajectory VALUES(?,?,?,?,?,?,0)',
                   (k, tick/20, x,y,math.remainder(h-math.pi/2, 2*math.pi),v))


def rollout(out, traffic, model, seed, starts):
    joint = traffic is not None
    name = 'joint' if joint else 'reference'
    folder = out / name
    folder.mkdir()
    history = sim.prepare(folder, replace=VRU)
    agent = FlowAgent(model, waymo_map(sim.rec, ROUTE), types=TYPES, seed=seed,
                      signals=lambda t: signal_colors(sim.rec,t))
    expected, frames, plans, blocks, bg = {}, [], [], [], []
    memory = deque(maxlen=11)
    with closing(sqlite3.connect(history.path)) as db:
        for k in VRU:
            for i in range(21 if joint else 91):
                insert(db, expected, k, i, reference(k,i))
        db.commit()
        env, scene = sim.setup(history, starts)
        with closing(env):
            obs, _ = env.reset(seed=42, options={'scenario': scene})
            for tick in range(2,181):
                o = obs['F1']
                clock = tick/20
                assert abs(o.elapsed_sim_time-clock) < 1e-5
                ego, near = sim.view(o)
                scene_now = {0: ego}
                for key, state in near.items():
                    if key.startswith(PREFIX):
                        scene_now[int(key[len(PREFIX):])] = state
                for k in VRU:
                    observed = scene_now[k]
                    planned = expected[k,tick]
                    assert np.linalg.norm(np.subtract(observed[:2], planned[:2])) < .002, (k,clock,observed,planned)
                if tick%2 == 0:
                    memory.append(scene_now)
                if joint and tick%10 == 0 and 40 <= tick < 180:
                    noise = seed + tick//10
                    xy, yaw, ids, states, tokens = traffic.plan(memory,clock,noise)
                    blocks.append(dict(clock=clock,seed=noise,ids=ids,tokens=tokens,
                                       history=states.tolist(),xy=xy.tolist(),heading=yaw.tolist()))
                    for j,k in enumerate(VRU):
                        prev = np.array(scene_now[k][:2])
                        for step, point in enumerate(xy[j],1):
                            speed = np.linalg.norm(point-prev)*10
                            insert(db,expected,k,tick//2+step,(*point,yaw[j,step-1],speed))
                            prev = point
                    db.commit()
                action = agent.act(o)
                if tick >= 42 and (tick-42)%4 == 0:
                    assert all(PREFIX+str(k) in agent.ids for k in VRU)
                    plans.append(dict(clock=clock,action=action,ids=agent.ids,path=agent.path.tolist(),
                                      vru_inputs=[agent.features['neighbor_past'][agent.ids.index(PREFIX+str(k))].tolist()
                                                  for k in VRU]))
                car = box(ego)
                for k, state in scene_now.items():
                    if k not in (0,*VRU):
                        if np.linalg.norm(state[:2]-ORIGIN)<40:
                            bg.append(dict(clock=clock,id=k,x=state[0],y=state[1],h=state[2],v=state[3],w=state[4],l=state[5]))
                        continue
                    x,y,h,v,w,length=state
                    body = box(state)
                    frames.append(dict(clock=clock,id=k,x=x,y=y,h=h,v=v,w=w,l=length,
                        gap=car.distance(body),cross_gap=body.distance(CROSS),
                        contact=' '.join(c.collidee_id for c in o.events.collisions) if not k else '',
                        offroad=int(o.events.off_road) if not k else '',a=action[0] if not k and tick<180 else '',
                        yaw_rate=action[1] if not k and tick<180 else ''))
                if tick==180:
                    break
                obs,_,done,truncated,_ = env.step({'F1':action})
                assert not any(done.values()) and not any(truncated.values())
    sim.write(folder,'frames',frames)
    sim.write(folder,'background',bg)
    for label,data in [('flow',plans),('smart',blocks)]:
        (folder/(label+'.json')).write_text(json.dumps(data,allow_nan=False))
    print(name,len(plans),len(blocks),frames[-4])


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('seed', type=int, default=42, nargs='?')
    parser.add_argument('--near', action='store_true')
    args = parser.parse_args()
    seed = args.seed
    starts = {'F1': (np.array([-7788.57, -6661.]), -math.pi/2, 8.)} if args.near else START
    out = ROOT/'results_vru'/datetime.now().strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True)
    print(out)
    (out/'setup.json').write_text(json.dumps(dict(seed=seed,scenario=sim.rec.scenario_id,route=ROUTE,near=args.near)))
    traffic = Traffic(sim.rec)
    model = sim.load()
    rollout(out, traffic, model, seed, starts)
    rollout(out, None, model, seed, starts)


if __name__ == '__main__':
    main()
