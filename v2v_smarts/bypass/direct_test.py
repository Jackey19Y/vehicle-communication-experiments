"""Geometry, temporal packing and independent/combined inference regression checks."""
import math,sys
from pathlib import Path
import numpy as np
import sim as s
from smarts_adapter import Batch,Geometry,actors,anchor,centers,infer,track,smart_map,FlowAgent
from adapter import torch,NuPlanDataSample
from smarts.core.coordinates import Point

def check_geometry():
    geom=Geometry()
    for h in [-math.pi,-1.,.7,math.pi/2]:
        e=(3.,7.,h,5.,1.47,3.68)
        origin,rot=anchor(e,geom)
        assert np.allclose((e[:2]-origin)@rot,[1.5,0])
        n=(*(origin+rot@np.array([9.,1.8])),h+.25,4.,2.,4.)
        hist=[(e,{})]*19+[(e,{'p':n})]*2
        a,ids=actors(hist,{'p':2},geom)
        assert ids==['p'] and np.allclose(a['neighbor_past'][0,:,:2],[9.,1.8])
        assert np.all(a['neighbor_past'][0,:,9]==1)
        assert np.allclose(a['ego_current'][:6],[0,0,1,0,5,0])
        assert np.allclose(centers(np.array([[2.,1.,0.,1.]]),geom)[0],[.5,2.5,0.,1.])
        assert np.allclose(centers(np.array([[0.,0.,1.,0.]]),geom)[0],[0.,0.,1.,0.])
    print('Passed rotation/translation, rear axle, category and padding checks.')

@torch.inference_mode()
def check_batch(root):
    model=s.load()
    p=np.load(root/'direct_inputs.npz')
    inputs=[{k.split('_',1)[1]:p[k][i] for k in p.files if k.startswith('100_')} for i in range(3)]
    for cfg in (False,True):
        model.cfg_weight=model.flow_ode.cfg_weight=1.8 if cfg else 1.
        batch=infer(model,inputs,67,cfg)
        torch.manual_seed(67)
        samples=[]
        for a in inputs:
            # Plain upstream type, one ego per call. Same random stream as one batch.
            d=NuPlanDataSample(batched=True,**{k:torch.from_numpy(v[None]) for k,v in a.items()})
            samples.append(model(d,mode='inference',use_cfg=cfg,cfg_weight=model.cfg_weight)[0,0].numpy())
        err=abs(batch-np.stack(samples))
        print('CFG',cfg,'max xy error (m)',err[:,:,:2].max(),'max heading vector error',err[:,:,2:].max())
        assert err[:,:,:2].max()<.002 and err[:,:,2:].max()<.001
        if not cfg:assert np.array_equal(batch,np.load(root/'direct_raw.npz')['100'])
    # Compare the public act() API with the first ego of a fresh synchronized rollout.
    model.cfg_weight=model.flow_ode.cfg_weight=1.
    history=next(p for p in s.os.scandir(root) if p.name=='history.shf')
    env,scenario=s.setup(history)
    with s.closing(env):
        obs,_=env.reset(seed=42,options={'scenario':scenario})
        ego=obs['F1'].ego_vehicle_state
        lanes=[lane for lane,_ in scenario.road_map.nearest_lanes(Point(*ego.position[:2]),radius=100)
               if lane.is_drivable and len(lane.center_polyline)>1]
        corridor={str(k) for group in s.GROUPS for k in group}
        route_ids=[l.lane_id for l in lanes if l.lane_id.split('_')[0] in corridor]
        print('RoadMap fragments on the route:',len(route_ids))
        road=smart_map(lanes,route_ids)
        actor=FlowAgent(model,road,types={'history-vehicle-'+str(t.id):t.object_type for t in s.rec.tracks})
        for step in range(42):
            action=actor.act(obs['F1'])
            assert np.isfinite(action).all()
            if step<40:assert action==(0.,0.)
            obs,*_=env.step({r:(action if r=='F1' else (0.,0.)) for r in obs})
        assert actor.raw.shape==(80,4) and len(actor.history)==21
        print('Passed Agent.act, live SMARTS RoadMap with',len(lanes),'lane fragments:',action)
        actor.reset()
        assert actor.raw is None and not actor.history
if __name__=='__main__':
    check_geometry()
    check_batch(Path(sys.argv[1]))
