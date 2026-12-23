import numpy as np
import os
from pathlib import Path
from smarts.sstudio import gen_scenario, sstypes as t
from smarts.core.scenario import Scenario
from runner import environment, describe
root=Path(__file__).resolve().parent
src=str(root/'motion_data_one_scenario.tfrecord')
sid='637f20cafde22ff8'
scene=root/'scene'
scene.mkdir(exist_ok=True)
from prepare import prepare
src=prepare(root)
gen_scenario(t.Scenario(map_spec=t.MapSpec(source=src+'#'+sid,lanepoint_spacing=1.),
 traffic_histories=[t.TrafficHistoryDataset(name='waymo',source_type='Waymo',input_path=src,scenario_id=sid)]),output_dir=scene)
import sqlite3,shutil,math
from dataclasses import replace
from smarts.core.plan import default_entry_tactic
from contextlib import ExitStack,closing
from policy import Driver, Leader
from network import Network
hist=root/'aligned.shf'
shutil.copyfile(scene/'build/waymo.shf',hist)
with sqlite3.connect(hist) as db:
    rows=db.execute('''select a.vehicle_id,a.sim_time,a.position_x,a.position_y,a.heading_rad,a.speed,
    b.position_x,b.position_y,b.heading_rad,b.speed from Trajectory a join Trajectory b
    on a.vehicle_id=b.vehicle_id and b.sim_time=round(a.sim_time+0.1,2)''').fetchall()
    db.executemany('insert into Trajectory values (?,?,?,?,?,?,0)',[
        (k,round(t0+.05,2),(x+X)/2,(y+Y)/2,h+math.remainder(H-h,2*math.pi)/2,(v+V)/2)
        for k,t0,x,y,h,v,X,Y,H,V in rows])
ids=['1645','1670','1678']
with db:db.execute("delete from Trajectory where vehicle_id in (1645,1670,1678)")
def start(stack):
    sc=Scenario(str(scene),traffic_history=Scenario.discover_traffic_histories(scene)[0])
    missions=sc.discover_missions_of_traffic_histories()
    ms={}
    for j,k in enumerate(ids):
        pos,v=sc.get_vehicle_start_at_time(k,4.)
        pos=replace(pos,position=np.array(sc.traffic_history.vehicle_pose_at_time(k,4.)[:2]),from_front_bumper=False)
        ms['ego'+str(j)]=replace(missions[k],vehicle_spec=None,start=pos,start_time=0,entry_tactic=replace(default_entry_tactic(v),start_time=0))
    sc=Scenario(str(scene),missions=ms,traffic_history=next(p for p in os.scandir(root) if p.name==hist.name))
    env=stack.enter_context(closing(environment(scene,3,42)))
    env.unwrapped.smarts.traffic_history_provider.start_time=3.9
    obs,_=env.reset(seed=42,options=dict(scenario=sc,start_time=0))
    print(describe(env),len(env.unwrapped.smarts.vehicle_index.vehicles))
    for k,o in obs.items():
        e=o.ego_vehicle_state
        print(k,o.elapsed_sim_time,e.id,e.position,e.lane_id,e.speed,e.bounding_box,[(n.id,n.lane_id) for n in o.neighborhood_vehicle_states if abs(n.position[1]+6703)<2])
    return env,obs
import csv, json
from datetime import datetime
out=root.parents[1]/'results_waymo'/datetime.now().strftime('%Y%m%d_%H%M%S')
out.mkdir(parents=True)
def save(name,rows):
    with (out/(name+'.csv')).open('w',newline='') as h:
        writer=csv.DictWriter(h,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
frames=[];acts=[];pkts=[];background=[]
def run(case):
    with ExitStack() as stack:
        env,obs=start(stack)
        net=Network(case.split('_')[0],42,stack)
        ds=[Leader(),Driver(),Driver()]
        for i in range(101):
            es=[obs['ego'+str(j)].ego_vehicle_state for j in range(3)]
            row=dict(case=case,tick=i,time=i/20,record_s=round(obs['ego0'].elapsed_sim_time+3.9,3))
            assert abs(row['record_s']-4-i/20)<1e-5
            for r,e in zip('ABC',es):
                row.update({r+'_'+k:v for k,v in dict(x=e.position[0],y=e.position[1],v=e.speed,lane=e.lane_id,heading=float(e.heading),length=e.bounding_box.length,width=e.bounding_box.width).items()})
            for j,p in enumerate(['AB','BC']):
                row[p]=es[j+1].position[0]-es[j].position[0]-(es[j].bounding_box.length+es[j+1].bounding_box.length)/2
            row['events']=' '.join(k+str(o.events) for k,o in obs.items() if o.events.collisions or o.events.off_road)
            bg=[v for v in env.unwrapped.smarts.vehicle_index.vehicles if v.id.startswith('history-')]
            row['bg']=len(bg)
            for v in bg:
                background.append(dict(case=case,tick=i,id=v.id,x=v.position[0],y=v.position[1],heading=float(v.heading),length=v.chassis.dimensions.length,width=v.chassis.dimensions.width))
            frames.append(row)
            if i==100 or row['events']:break
            seq=ds[0].sample(i,net.samples)
            if seq is not None:net.send(0,i,seq,i)
            inbox=net.deliver(i)
            actions={}
            for j,r in enumerate('ABC'):
                k='ego'+str(j);e=es[j];lead=None
                if j:
                    front=[n for n in obs[k].neighborhood_vehicle_states if (j==1 or n.id=='ego1') and n.position[0]<e.position[0] and abs(n.position[1]-e.position[1])<1.8 and math.cos(n.heading-e.heading)>.95]
                    n=max(front,key=lambda n:n.position[0],default=None)
                    if n:lead=(n.id,n.speed)
                d=ds[j]
                actions[k],acc=d.act(i,e.speed,lead,inbox[r])
                if d.started==i and d.packet:d.packet['used_tick']=i
                acts.append(dict(case=case,tick=i,role=r,lead=lead[0] if lead else '',acc=actions[k][0],lead_acc=acc,source=d.source,confirm=d.confirm,command=d.started))
            obs,_,done,trunc,_=env.step(actions)
            if any(done.values()) or any(trunc.values()):print('termination',done,trunc)
        pkts.extend(dict(case=case,**p) for p in net.log)
        print('END',case,i,row,[d.started for d in ds])
print(out)
for case in ['off','one','relay','outage','late','relay_repeat']:
    try:run(case)
    finally:
        for name,rows in [('frames',frames),('actions',acts),('packets',pkts),('background',background)]:
            if rows:save(name,rows)
