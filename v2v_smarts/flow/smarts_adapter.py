"""SMARTS centre poses <-> nuPlan rear-axle coordinates. No behaviour policy."""
from dataclasses import dataclass, fields
import math
import numpy as np
from collections import deque
from smarts.core.agent import Agent
if __package__:
    from .adapter import NuPlanDataSample, torch
else:
    from adapter import NuPlanDataSample, torch

@dataclass(frozen=True)
class Geometry:
    rear: float = 1.5
    wheelbase: float = 3.0

def rotation(h):
    return np.array([[math.cos(h),-math.sin(h)],[math.sin(h),math.cos(h)]])

def anchor(own,geom):
    rot=rotation(own[2])
    return np.asarray(own[:2])-geom.rear*rot[:,0],rot

def centers(pred,geom):
    # Preserve all original samples. Translate the rear axle at each predicted yaw
    # to the centre, and shift the origin from the current rear axle to centre.
    out=pred.copy()
    angle=np.arctan2(pred[...,3],pred[...,2])
    out[...,0]+=geom.rear*(np.cos(angle)-1)
    out[...,1]+=geom.rear*np.sin(angle)
    return out

class Batch(NuPlanDataSample):
    def repeat(self,num_repeat):
        # The decoder and flags use [full batch, masked batch].
        if not self.batched:return super().repeat(num_repeat)
        return NuPlanDataSample(batched=True,**{
            f.name:torch.cat([getattr(self,f.name)]*num_repeat,dim=0)
            for f in fields(NuPlanDataSample) if f.name!='batched'})

@torch.inference_mode()
def infer(model,inputs,seed,cfg):
    data=Batch(batched=True,**{k:torch.from_numpy(np.stack([a[k] for a in inputs])) for k in inputs[0]})
    assert not model.model_decoder._forward_hooks
    torch.manual_seed(seed)
    raw=model(data,mode='inference',use_cfg=cfg,cfg_weight=model.flow_ode.cfg_weight)[:,0]
    assert raw.shape==(len(inputs),80,4) and torch.isfinite(raw).all()
    return raw.cpu().numpy()

def actors(hist,types,geom):
    assert len(hist)==21
    own,seen=hist[-1]
    origin,rot=anchor(own,geom)
    def local(state,ego=False):
        x,y,h,v,w,l=state
        a=h-own[2];c,q=math.cos(a),math.sin(a)
        pos=([x,y]-origin)@rot
        if ego:pos-=geom.rear*np.array([c,q])
        return (*pos,c,q,v*c,v*q,w,l)
    past=np.zeros((21,14),np.float32)
    past[:,:6]=np.array([local(e,True)[:6] for e,_ in hist])
    past[:,6:8]=np.diff(past[:,4:6],axis=0,prepend=past[:1,4:6])/.1
    past[:,8:10]=own[4:6];past[:,10]=1
    ego=np.zeros(16,np.float32)
    ego[:8]=past[-1,:8]
    if own[3]>=.2:
        rate=math.remainder(own[2]-hist[-2][0][2],2*math.pi)/.1
        ego[8:10]=math.atan(rate*geom.wheelbase/own[3]),np.clip(rate,-.95,.95)
    ego[10:]=past[-1,8:]
    keys=sorted(seen,key=lambda k:(np.linalg.norm(seen[k][:2]-origin),k))
    vulnerable=[k for k in keys if types.get(k,1) in (2,3)]
    if len(keys)>32:
        keep=set(vulnerable[:10]+[k for k in keys if k not in vulnerable])
        keep.update(vulnerable[10:10+max(0,32-len(keep))])
        keys=[k for k in keys if k in keep]
    keys=keys[:32]
    nb=np.zeros((32,21,11),np.float32)
    for i,k in enumerate(keys):
        value=seen[k]
        for j in range(20,-1,-1):
            value=hist[j][1].get(k,value)
            nb[i,j,:8]=local(value)
        nb[i,:,7+types.get(k,1)]=1
    return dict(ego_current=ego,ego_past=past,neighbor_past=nb,map_objects=np.zeros((5,10),np.float32)),keys

def lane_feature(xy,left,right):
    ds=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
    sample=np.linspace(0,ds[-1],20)
    def interp(xs):
        return np.stack([np.interp(sample,ds,v) for v in xs.T],axis=1)
    p=interp(xy)
    tang=np.gradient(p,axis=0)
    n=tang[:,::-1]*[-1,1]/np.maximum(.001,np.linalg.norm(tang,axis=1,keepdims=True))
    return p,np.diff(p,axis=0,append=p[-1:]),n*interp(left[:,None]),-n*interp(right[:,None])

class Map:
    def __init__(self,features,route):
        self.features=features
        self.route=set(route)
    def encode(self,origin,rot,signals,*,prune=False,midpoint=False):
        dist=lambda f:np.min(np.sum((f[2][0]-origin)**2,axis=1))
        if midpoint:dist=lambda f:np.sum((f[2][0][10]-origin)**2)
        order=sorted(((dist(f),i) for i,f in enumerate(self.features)))
        lanes=np.zeros((70,20,12),np.float32)
        limits=np.zeros((70,1),np.float32)
        on=[]
        for j,(d,i) in enumerate(order[:70]):
            if d>100**2:break
            k,limit,(p,delta,l,r)=self.features[i]
            lanes[j,:,:8]=np.column_stack([(p-origin)@rot,delta@rot,l@rot,r@rot])
            lanes[j,:,8+signals.get(k,3)]=1
            limits[j]=limit
            if k in self.route and len(on)<25 and (not prune or lanes[j,:,0].max()>-5):on.append(j)
        routes=np.zeros((25,20,12),np.float32)
        rs=np.zeros((25,1),np.float32)
        if not on:raise ValueError('No route lanes visible in the local map')
        routes[:len(on)]=lanes[on];rs[:len(on)]=limits[on]
        return dict(lanes=lanes,lanes_speedlimit=limits,lanes_has_speedlimit=limits>0,
                    routes=routes,routes_speedlimit=rs,routes_has_speedlimit=rs>0)

def waymo_map(rec,route,*,fixed_width=False,chunks=False):
    lines={}
    for f in rec.map_features:
        for attr in ('road_line','road_edge'):
            if f.HasField(attr):lines[f.id]=np.array([(p.x,p.y) for p in getattr(f,attr).polyline])
    features=[]
    for f in rec.map_features:
        if not f.HasField('lane') or len(f.lane.polyline)<2 or f.lane.type==3:continue
        lane=f.lane
        xy=np.array([(p.x,p.y) for p in lane.polyline])
        def width(boundaries):
            w=np.full(len(xy),1.65)
            for b in boundaries:
                points=lines.get(b.boundary_feature_id)
                if points is None or len(points)<2:continue
                ix=slice(b.lane_start_index,b.lane_end_index+1)
                d=np.sqrt(((xy[ix,None,:]-points[None,:,:])**2).sum(axis=2).min(axis=1))
                w[ix]=np.where((d>=.85)&(d<=3.0),d,1.65)
            return w
        l,r=width(lane.left_boundaries),width(lane.right_boundaries)
        if fixed_width:l[:]=r[:]=1.65
        ds=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
        if ds[-1]<1.e-6:continue
        n=math.ceil(ds[-1]/40) if chunks else 1
        for i in range(n):
            if n>1:
                seq=np.linspace(i*ds[-1]/n,(i+1)*ds[-1]/n,20)
                part=np.stack([np.interp(seq,ds,z) for z in xy.T],axis=1)
                fit=lane_feature(part,np.interp(seq,ds,l),np.interp(seq,ds,r))
            else:
                fit=lane_feature(xy,l,r)
            features.append((f.id,lane.speed_limit_mph*.44704,fit))
    return Map(features,route)

def signal_colors(rec,clock):
    # Use only the latest observed map state. Order: green/yellow/red/unknown.
    index=np.searchsorted(rec.timestamps_seconds,clock+1e-4,side='right')-1
    if not 0<=index<len(rec.dynamic_map_states):return {}
    return {s.lane:{1:2,2:1,3:0,4:2,5:1,6:0,7:2,8:1}.get(s.state,3)
            for s in rec.dynamic_map_states[index].lane_states}

def smart_map(lanes,route):
    """Use SMARTS RoadMap.Lane objects with centre polylines and lane IDs."""
    features=[]
    for lane in lanes:
        if not lane.is_drivable:continue
        xy=np.asarray([(p.x,p.y) for p in lane.center_polyline])
        if len(xy)<2:continue
        ds=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
        if ds[-1]<1e-6:continue
        w=np.asarray([lane.width_at_offset(float(d))[0]/2 for d in ds])
        features.append((lane.lane_id,lane.speed_limit or 0.,lane_feature(xy,w,w)))
    return Map(features,route)

def observation(obs):
    def state(e):
        return (*map(float,e.position[:2]),float(e.heading)+math.pi/2,float(e.speed),
                float(e.bounding_box.width),float(e.bounding_box.length))
    return state(obs.ego_vehicle_state),{e.id:state(e) for e in obs.neighborhood_vehicle_states}

def track(path,v):
    """Convert centre samples to SMARTS Direct (m/s², rad/s). No obstacle input."""
    ts=np.arange(1,11)/10
    a=2*np.sum(ts**2*(path[:10,0]-ts*v))/np.sum(ts**4)
    x,y=path[8,:2]
    yaw=2*v*y/max(4.,x*x+y*y)
    return float(np.clip(a,-6.,2.)),float(np.clip(yaw,-.38,.38))

class FlowAgent(Agent):
    """One stateful AgentType.Direct policy per ego. Shared model, separate history."""
    def __init__(self,model,roadmap,*,types=None,signals=None,geometry=Geometry(),seed=42,cfg=False,plan_hz=5):
        if plan_hz not in (5,10):raise ValueError("Plan at 5 or 10 Hz")
        self.period=20//plan_hz
        self.model=model
        self.roadmap=roadmap
        self.types=types or {}
        self.signals=signals
        self.geometry=geometry
        self.seed=seed
        self.cfg=cfg
        self.reset()

    def reset(self):
        self.history=deque(maxlen=21)
        self.clock=None
        self.tick=-1
        self.action=(0.,0.)
        self.path=self.raw=self.features=None
        self.ids=[]

    def observe(self,obs):
        t=float(obs.elapsed_sim_time)
        if self.clock is not None:
            if t<self.clock:self.reset()
            elif not math.isclose(t-self.clock,.05,abs_tol=1e-5):
                raise ValueError('Expected consecutive SMARTS observations at 20 Hz')
        self.clock=t
        self.tick+=1
        if self.tick%2==0:self.history.append(observation(obs))
        if self.tick<40 or self.tick%self.period:return False
        self.features,self.ids=actors(self.history,self.types,self.geometry)
        colors=self.signals(t) if self.signals else {}
        self.features.update(self.roadmap.encode(*anchor(self.history[-1][0],self.geometry),colors))
        return True

    @staticmethod
    def act_batch(agents,observations):
        """Advance synchronized egos once in a stable order, returning Direct actions."""
        if len(agents)!=len(observations) or not agents:raise ValueError('Invalid batch')
        first=agents[0]
        if any(a.model is not first.model or a.seed!=first.seed or a.cfg!=first.cfg or a.period!=first.period for a in agents):
            raise ValueError('A batch needs one model, sample seed and CFG configuration')
        ready=[a.observe(obs) for a,obs in zip(agents,observations)]
        if any((a.tick,a.clock)!=(first.tick,first.clock) for a in agents):
            raise ValueError('Ego clocks differ')
        if all(ready):
            raw=infer(first.model,[a.features for a in agents],first.seed+first.tick//4+10000*(first.tick%4//2),first.cfg)
            for a,p in zip(agents,raw):
                a.raw=p.copy()
                a.path=centers(p,a.geometry)
                a.action=track(a.path,a.history[-1][0][3])
        result=[]
        for a,obs in zip(agents,observations):
            speed=float(obs.ego_vehicle_state.speed)
            acc,yaw=a.action
            result.append((max(-20*speed,min(acc,20*(20-speed))),yaw))
        return result

    def act(self,obs,**configs):
        return self.act_batch([self],[obs])[0]
