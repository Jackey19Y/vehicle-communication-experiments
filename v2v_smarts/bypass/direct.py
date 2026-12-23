"""Direct Flow-Planner trials on SMARTS, no external intervention."""
import sys,os,json,math
import numpy as np
from datetime import datetime
import sim as s
from smarts_adapter import FlowAgent,actors,anchor,centers,infer,waymo_map,signal_colors,Geometry
from adapter import OmegaConf,HERE

class RecordedAgent(FlowAgent):
    """Record raw rear-axle outputs, without editing them."""
    def reset(self):
        super().reset()
        self.record={}
        self.examples={}

    def observe(self,obs):
        if self.tick>=40 and self.tick%self.period==0:
            self.record[str(self.tick)]=self.raw
            if self.tick in (40,60,100,120):
                self.examples.update({f'{self.tick}_{k}':a for k,a in self.features.items()})
        return super().observe(obs)

class Direct:
    def __init__(self,roadmap,geom,cfg,seed=42):
        self.map=roadmap
        self.geom=geom
        self.types={'history-vehicle-'+str(t.id):t.object_type for t in s.rec.tracks}
        self.cfg=cfg
        self.seed=seed
        self.raw={}
        self.mode='direct'
        self.examples={}

    def encode(self,hist,clock):
        a,ids=actors(hist,self.types,self.geom)
        lights={} if self.mode=='unlit' else signal_colors(s.rec,clock)
        if self.mode in ('oldmap','nearest','whole'):
            old,_=s.sample(hist,range(3),nearest=self.mode=='nearest',whole=self.mode=='whole')
            for k in ('lanes','routes'):
                old[k][...,0]+=self.geom.rear*old[k].any(axis=-1)
            a.update({k:v for k,v in old.items() if k.startswith(('lanes','routes'))})
        else:
            a.update(self.map.encode(*anchor(hist[-1][0],self.geom),lights,prune=self.mode=='prune',midpoint=self.mode in ('midpoint','midcfg')))
        return a,ids

    def __call__(self,model,tick,inputs,neighbors,hist):
        seed=self.seed+tick//4
        raw=infer(model,inputs,seed,self.cfg)
        self.raw[str(tick)]=raw
        if tick in (40,60,100,120):
            for k in inputs[0]:
                self.examples[f'{tick}_{k}']=np.stack([a[k] for a in inputs])
        return centers(raw,self.geom)

if __name__=='__main__':
    out=s.HERE.parents[1]/'results_bypass'/('direct_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    out.mkdir()
    print(out)
    hist=s.prepare(out)
    model=s.load()
    route=[k for group in s.GROUPS for k in group]
    for name in sys.argv[1:] or ('direct','native'):
        mode,_,seed=name.partition('_')
        assert mode in ('native','direct','free','unlit','oldmap','centre','prune','chunk','width','midpoint','nearest','whole','midcfg','fast','fastmid')
        roadmap=waymo_map(s.rec,route,fixed_width=mode=='width',chunks=mode=='chunk')
        cfg=mode in ('native','midcfg')
        weight=OmegaConf.load(HERE/'upstream/flow_planner/script/model/flow_planner.yaml').cfg_weight if cfg else 1.
        model.flow_ode.cfg_weight=model.cfg_weight=weight
        geom=Geometry(rear=0.) if mode=='centre' else Geometry()
        p=Direct(roadmap,geom,cfg,int(seed or 42))
        p.mode=mode
        print('native CFG',cfg,'weight',weight)
        if mode in ('direct','native','free','fast','fastmid'):
            if mode=='fastmid':
                from functools import partial
                roadmap.encode=partial(roadmap.encode,midpoint=True)
            agents=[RecordedAgent(model,roadmap,types=p.types,signals=lambda t:signal_colors(s.rec,t),
                                  geometry=geom,seed=p.seed,cfg=cfg,plan_hz=10 if mode.startswith('fast') else 5) for _ in s.FLOW]
            s.run(name,out,hist,model,agents=agents)
            p.raw={k:np.stack([a.record[k] for a in agents]) for k in agents[0].record}
            p.examples={k:np.stack([a.examples[k] for a in agents]) for k in agents[0].examples}
        else:
            s.run(name,out,hist,model,p,encoder=p.encode)
        np.savez_compressed(out/(name+'_raw.npz'),**p.raw)
        np.savez_compressed(out/(name+'_inputs.npz'),**p.examples)
