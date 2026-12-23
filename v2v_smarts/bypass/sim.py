"""Three independent Flow-Planner ego policies on the westbound Waymo corridor."""
import csv, json, math, os, shutil, sqlite3, sys, time
from contextlib import closing
from datetime import datetime
from pathlib import Path
import numpy as np
import gymnasium as gym
from smarts.core.agent_interface import AgentInterface,AgentType,DoneCriteria
from smarts.core.plan import Start,NavigationMission,EndlessGoal
from smarts.core.coordinates import Heading
from smarts.sstudio.sstypes import TrapEntryTactic
from smarts.core.scenario import Scenario
from smarts.waymo.waymo_open_dataset.protos.scenario_pb2 import Scenario as Record

HERE=Path(__file__).resolve().parent
W=HERE.parent/'waymo'
SCENE=W/'scene'
sys.path.insert(0,str(HERE.parent/'flow'))
from adapter import load, NuPlanDataSample, torch

FLOW=('F1','F2','F3')
# westbound progress in metres from x=-7800, centreline group, initial speed
INIT=dict(D=(22.5,1,5.),E=(15.8,1,5.),F1=(-37.,1,11.8),F2=(-56.,1,11.8),F3=(-45.,0,10.5))
REPLACE=[1629,1644,1645]
GROUPS=((482,446,444,434,437),(499,447,439),(484,450,440))
rec=Record.FromString((W/'motion_data_one_scenario.tfrecord').read_bytes()[12:-4])
LANES={f.id:np.array([(p.x,p.y) for p in f.lane.polyline]) for f in rec.map_features if f.HasField('lane') and len(f.lane.polyline)>1}
LIMIT={f.id:f.lane.speed_limit_mph*.44704 for f in rec.map_features if f.id in LANES}
def line(group):
    xy=np.vstack([LANES[k] for k in GROUPS[group]])
    return xy[np.argsort(-xy[:,0])]
LINES=list(map(line,range(3)))
def center(s,g):
    xy=LINES[g]
    return float(np.interp(s+7800,-xy[:,0],xy[:,1]))
def pose(s,g):
    return np.array([-7800-s,center(s,g)]),math.atan2(center(s+1,g)-center(s-1,g),-2)
def prepare(out, replace=REPLACE):
    hist=out/'history.shf'
    shutil.copyfile(SCENE/'build/waymo.shf',hist)
    with closing(sqlite3.connect(hist)) as db:
        db.executemany('delete from Trajectory where vehicle_id=?',[(k,) for k in replace])
        rows=db.execute('''select a.vehicle_id,a.sim_time,a.position_x,a.position_y,a.heading_rad,a.speed,
           b.position_x,b.position_y,b.heading_rad,b.speed from Trajectory a join Trajectory b
           on a.vehicle_id=b.vehicle_id and b.sim_time=round(a.sim_time+0.1,2)''').fetchall()
        db.executemany('insert into Trajectory values (?,?,?,?,?,?,0)',[
           (k,round(t+.05,2),(x+X)/2,(y+Y)/2,h+math.remainder(H-h,2*math.pi)/2,(v+V)/2)
           for k,t,x,y,h,v,X,Y,H,V in rows])
        db.commit()
    return next(p for p in os.scandir(out) if p.name==hist.name)

def setup(history, starts=None):
    ms={}
    if starts is None:
        starts={r:(*pose(s,g),v) for r,(s,g,v) in INIT.items()}
    for r,(xy,yaw,v) in starts.items():
        ms[r]=NavigationMission(start=Start(xy,Heading(yaw-math.pi/2),from_front_bumper=False),
            goal=EndlessGoal(),start_time=0,entry_tactic=TrapEntryTactic(start_time=0,exclusion_prefixes=('history-',),default_entry_speed=v))
    scenario=Scenario(str(SCENE),missions=ms,traffic_history=history)
    interfaces={k:AgentInterface.from_type(AgentType.Direct,signals=False,
        done_criteria=DoneCriteria(collision=False,off_road=False,off_route=False,wrong_way=False)) for k in ms}
    env=gym.make('smarts.env:hiway-v1',scenarios=[str(SCENE)],agent_interfaces=interfaces,seed=42,
        fixed_timestep_sec=.05,headless=True,observation_options='unformatted',action_options='unformatted',disable_env_checker=True)
    return env,scenario

def features():
    for k,xy in LANES.items():
        ds=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
        if ds[-1]<1:continue
        ends=np.linspace(0,ds[-1],math.ceil(ds[-1]/40)+1)
        for a,b in zip(ends,ends[1:]):
            p=np.stack([np.interp(np.linspace(a,b,20),ds,z) for z in xy.T],axis=1)
            delta=np.diff(p,axis=0,append=p[-1:])
            normal=np.gradient(p,axis=0)[:,::-1]*[-1,1]
            normal*=1.65/np.maximum(.001,np.linalg.norm(normal,axis=1,keepdims=True))
            yield k,p,delta,normal
MAP=list(features())
def vec(e):
    return (*map(float,e.position[:2]),float(e.heading)+math.pi/2,float(e.speed),float(e.bounding_box.width),float(e.bounding_box.length))

def view(o):
    return vec(o.ego_vehicle_state),{n.id:vec(n) for n in o.neighborhood_vehicle_states}

def sample(hist,route_groups,*,nearest=False,whole=False):
    (x,y,h,v,*_),nb=hist[-1]
    c,s=math.cos(h),math.sin(h)
    rot=np.array([[c,-s],[s,c]])
    def local(state):
        X,Y,H,V,w,l=state
        u=math.cos(H-h);q=math.sin(H-h)
        return [(X-x)*c+(Y-y)*s,-(X-x)*s+(Y-y)*c,u,q,V*u,V*q,w,l]
    near=sorted(nb,key=lambda k:(math.hypot(nb[k][0]-x,nb[k][1]-y),k))[:32]
    z=lambda *dims:np.zeros(dims,dtype=np.float32)
    past=z(21,14);ego=z(16);neighbors=z(32,21,11)
    for j,(own,nearby) in enumerate(hist):
        past[j,:6]=local(own)[:6]
        for i,k in enumerate(near):
            if k in nearby:neighbors[i,j]=local(nearby[k])+[1,0,0]
    ego[:6]=past[-1,:6]
    lanes=z(70,20,12);speeds=z(70,1);routes=z(25,20,12);rs=z(25,1)
    route={k for g in route_groups for k in GROUPS[g]}
    ri=0
    order=sorted(MAP,key=lambda t:(t[1][10,0]-x)**2+(t[1][10,1]-y)**2)
    if nearest:order=sorted(MAP,key=lambda t:np.min(np.sum((t[1]-[x,y])**2,axis=1)))
    for i,(k,p,d,n) in enumerate(order[:70]):
        a=lanes[i]
        a[:,:2]=(p-[x,y])@rot
        a[:,2:4]=d@rot;a[:,4:6]=n@rot;a[:,6:8]=-a[:,4:6]
        a[:,11]=1
        speeds[i]=LIMIT[k]
        if k in route and ri<25 and (whole or a[:,0].max()>-5):
            routes[ri]=a;rs[ri]=speeds[i];ri+=1
    assert ri>0
    return dict(ego_current=ego,ego_past=past,neighbor_past=neighbors,lanes=lanes,
        lanes_speedlimit=speeds,lanes_has_speedlimit=speeds>0,routes=routes,
        routes_speedlimit=rs,routes_has_speedlimit=rs>0,map_objects=z(5,10)),near

@torch.inference_mode()
def predict(model,inputs,seed):
    data=NuPlanDataSample(batched=True,**{k:torch.from_numpy(np.stack([o[k] for o in inputs])) for k in inputs[0]})
    torch.manual_seed(seed)
    paths=model(data,mode='inference',use_cfg=False,cfg_weight=1.)[:,0]
    assert paths.shape==(3,80,4) and torch.isfinite(paths).all()
    return paths.numpy()

def track(p,v):
    ts=np.arange(1,11)/10
    a=2*np.sum(ts**2*(p[:10,0]-ts*v))/np.sum(ts**4)
    x,y=p[8,:2]
    omega=2*v*y/max(4.,x*x+y*y)
    return float(np.clip(a,-6.,2.)),float(np.clip(omega,-.38,.38))

def write(out,name,rows):
    with (out/(name+'.csv')).open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def run(case,out,history,model,policy=None,tracker=track,guard=None,encoder=None,agents=None):
    env,sc=setup(history)
    with closing(env):
        obs,_=env.reset(seed=42,options={'scenario':sc})
        print('start',case,[(r,vec(o.ego_vehicle_state),o.ego_vehicle_state.lane_id) for r,o in obs.items()])
        assert set(obs)==set(INIT)
        fs=[];bg=[];plans=[];hits={};stop=set();mem={r:[] for r in FLOW}
        detours=set(); merging=set()
        names={o.ego_vehicle_state.id:r for r,o in obs.items()}
        with (out/(case+'_events.log')).open('w') as log:
            for tick in range(179):
                clock=round(obs['D'].elapsed_sim_time,3)
                assert abs(clock-.1-.05*tick)<1e-6
                es={r:o.ego_vehicle_state for r,o in obs.items()}
                for r,o in obs.items():
                    for hit in o.events.collisions:
                        other=names.get(hit.collidee_id,hit.collidee_id)
                        pair='+'.join(sorted([r,other]))
                        if pair not in hits:
                            print('contact',case,tick,clock,pair)
                            print(clock,pair,file=log,flush=True);hits[pair]=tick
                        stop.add(r)
                        if other in INIT:stop.add(other)
                if tick%2==0:
                    for r in FLOW:mem[r].append(view(obs[r]))
                if agents is not None:
                    assert guard is None and policy is None and case not in ('assist','route')
                    before=time.perf_counter()
                    values=agents[0].act_batch(agents,[obs[r] for r in FLOW])
                    control=dict(zip(FLOW,values))
                    latency=time.perf_counter()-before
                    if tick>=40 and tick%agents[0].period==0 and tick<178:
                        for r,agent in zip(FLOW,agents):
                            plans.append(dict(tick=tick,role=r,route_left=False,active=r not in stop,batch_ms=latency*1000,
                                ids=' '.join(agent.ids),a=agent.action[0],omega=agent.action[1],path=json.dumps(agent.path.tolist())))
                elif tick>=40 and tick%4==0 and tick<178:
                    inputs=[];neighbors=[]
                    for r in FLOW:
                        own,seen=mem[r][-1]
                        # Local routing only: no events or other agents' plans as inputs.
                        if case in ('route','assist') and INIT[r][1]==1 and any(
                            0<own[0]-x<42 and abs(center(-7800-x,1)-y)<1.45 and speed<.25
                            for x,y,heading,speed,w,l in seen.values()):
                            detours.add(r)
                        if encoder is None:
                            sample_in,near=sample(mem[r][-21:],[2] if r in detours else range(3))
                        else:
                            sample_in,near=encoder(mem[r][-21:],clock)
                        inputs.append(sample_in);neighbors.append(near)
                    before=time.perf_counter()
                    if policy is None:
                        paths=predict(model,inputs,42+tick//4)
                    else:
                        paths=policy(model,tick,inputs,neighbors,{r:mem[r][-21:] for r in FLOW})
                    latency=time.perf_counter()-before
                    control={}
                    for r,p,near in zip(FLOW,paths,neighbors):
                        control[r]=tracker(p,es[r].speed)
                        plans.append(dict(tick=tick,role=r,route_left=r in detours,active=r not in stop,batch_ms=latency*1000,
                            ids=' '.join(near),a=control[r][0],omega=control[r][1],path=json.dumps(p.tolist())))
                acts={}
                for r,e in es.items():
                    x,y,h,v,w,l=vec(e)
                    g=INIT[r][1];progress=-7800-x
                    a,yaw=0.,0.
                    source='cruise'
                    if tick<40:
                        source='warmup'
                    elif r in FLOW:
                        a,yaw=control[r];source='Flow'
                        if case=='assist' and r in detours:
                            # Yield until the adjacent passing car clears. Use only current observations.
                            blocked=False
                            for n in obs[r].neighborhood_vehicle_states:
                                s_n=-7800-n.position[0]
                                if abs(n.position[1]-center(s_n,2))>1.6:continue
                                ds=s_n-progress
                                if -max(10,6+3.5*(n.speed-v))<ds<5.5:
                                    blocked=True
                            if not blocked:
                                merging.add(r)
                            if r not in merging:
                                source='yield'
                                a=min(a,max(-1.5,(7.4-v)*2))
                            else:
                                # Geometric pursuit of the adjacent lane; retain Flow longitudinal action.
                                source='assist'
                                look=max(6.,.94*v)
                                dx=-look
                                dy=center(progress+look,2)-y
                                offset=-math.sin(h)*dx+math.cos(h)*dy
                                yaw=float(np.clip(2*v*offset/(dx*dx+dy*dy),-.38,.38))
                        if guard is not None:
                            a,source=guard(tick,r,view(obs[r]),a)
                    elif r=='D' and case!='free':
                        a=-8.;source='script_brake'
                    if r in stop:
                        a,yaw=-v*20,0.;source='contact'
                    a=max(-v*20,min(a,(20-v)*20))
                    acts[r]=(a,yaw)
                    fs.append(dict(tick=tick,clock=clock,role=r,x=x,y=y,h=h,v=v,progress=progress,
                        lateral=center(progress,g)-y,lane=e.lane_id,offroad=int(obs[r].events.off_road),
                        contacts=' '.join(z.collidee_id for z in obs[r].events.collisions),
                        a=a if tick<178 else '',omega=yaw if tick<178 else '',source=source))
                for obj in env.unwrapped.smarts.vehicle_index.vehicles:
                    if obj.id.startswith('history-'):
                        bg.append(dict(tick=tick,id=obj.id,x=obj.position[0],y=obj.position[1],h=float(obj.heading)+math.pi/2,
                            l=obj.chassis.dimensions.length,w=obj.chassis.dimensions.width))
                if tick==178:break
                obs,_,done,trunc,_=env.step(acts)
                assert not any(done.values()) and not any(trunc.values())
        for part,rows in [('frames',fs),('plans',plans),('background',bg)]:write(out,case+'_'+part,rows)
        for r in FLOW:
            f=[a for a in fs if a['role']==r]
            print(case,r,[(round(a['progress'],1),round(a['lateral'],2),round(a['v'],1),a['lane']) for a in f[::20]],'offroad',sum(a['offroad'] for a in f))

if __name__=='__main__':
    out=HERE.parents[1]/'results_bypass'/datetime.now().strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True)
    print(out)
    history=prepare(out)
    model=load()
    for case in sys.argv[1:] or ['free','crash','route','assist']:
        assert case in ('free','crash','route','assist')
        run(case,out,history,model)
