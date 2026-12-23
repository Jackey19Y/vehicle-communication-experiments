"""Matched turn indicator x horn experiment. One target per scene."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import itertools
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
import study_run as run

sys.path.insert(0,str(run.ROOT/"study/nuscenes"))
from turn_smart import draw, fingerprint
from turn_train import OUT, TurnAdapter, features

LIGHTS = ('none','left','right')
HORN = dict(on=10, duration=7, delay=10, response=30, radius=30., weight=1.)
SEEDS = (42,7,21,73,123)


def init():
    global ranker
    run.init()
    state = torch.load(OUT/'turn.pt',map_location='cpu',weights_only=True)
    assert tuple(state['signal_vocab'])==LIGHTS
    assert fingerprint(run.traffic.model)==state['backbone']
    ranker=TurnAdapter().eval()
    ranker.load_state_dict(state['weights'],strict=True)


class Interaction:
    def __init__(self,scene,light,horn,config):
        self.scene,self.light,self.horn,self.cfg=scene,light,horn,config
        self.ped=scene=='cross'
        self.k=2313 if self.ped else 101
        self.log=[]
        self.heard=False

    def initial(self):
        if self.ped:
            return {self.k:run.pedestrian(3.5)}
        return {self.k:run.sc.actor(-3.3,27,-math.pi/2+.16,7.5,1.85,4.5)}

    @torch.inference_mode()
    def step(self,traffic,history,tick,seed):
        ego,other=history[-1][0],history[-1][self.k]
        cfg=self.cfg
        if tick==cfg['on']:
            self.heard=self.horn and math.dist(ego[:2],other[:2])<=cfg['radius']
        elapsed=tick-cfg['on']-cfg['delay']
        active=self.heard and 0<=elapsed<cfg['response']
        values=np.array([[f[k][:3] for f in history] for k in (0,self.k)])
        c,s=math.cos(ego[2]),math.sin(ego[2])
        rot=np.array([[c,-s],[s,c]])
        values[0,:,:2]-=1.5*np.column_stack((np.cos(values[0,:,2]),np.sin(values[0,:,2])))
        origin=values[0,-1,:2].copy()
        values[:,:,:2]=(values[:,:,:2]-origin)@rot
        values[:,:,2]=np.unwrap(values[:,:,2]-ego[2],axis=1)
        dims=(other[4],other[5],1.7 if self.ped else 1.5)
        xy,yaw=draw(traffic.tp,traffic.model,values,dims,self.ped,seed,dense=True)
        x=features(torch.Tensor(values[None]),torch.Tensor(xy[None,:,4::5]),torch.Tensor([self.ped]))
        scores=ranker(x,torch.tensor([LIGHTS.index(self.light)]))[0].numpy()
        # Compare all candidates with a constant-speed ego, without consulting future actions.
        path=xy@rot.T+origin
        horizon=np.arange(1,21)/10
        ego_cv=ego[:2]+horizon[:,None]*ego[3]*rot[:,0]
        dist=np.linalg.norm(path[:,:20]-ego_cv,axis=-1).min(axis=1)
        bonus=cfg['weight']*np.clip(dist-dist.min(),0,2) if active else np.zeros_like(dist)
        pick=int(np.argmax(scores+bonus))
        self.log.append(dict(tick=tick,heard=self.heard,active=active,seed=seed,
                             scores=scores.tolist(),distance=dist.tolist(),bonus=bonus.tolist(),
                             raw=int(scores.argmax()),chosen=pick,xy=path[pick,:5].tolist()))
        prev=other
        pending=[]
        for pt,angle in zip(path[pick,:5],yaw[pick,:5]):
            h=math.remainder(float(angle)+ego[2],2*math.pi)
            v=float(np.linalg.norm(pt-prev[:2])*10)
            half=prev[2]+math.remainder(h-prev[2],2*math.pi)/2
            mid=(*((pt+prev[:2])/2),half,(v+prev[3])/2,*prev[4:])
            prev=(*pt,h,v,*prev[4:])
            pending.extend([{self.k:mid},{self.k:prev}])
        return pending,[pick]


def execute(item):
    out,scene,light,horn,seed,cfg=item
    driver=Interaction(scene,light,horn,cfg)
    with TemporaryDirectory(dir=out) as tmp:
        history=run.sim.prepare(Path(tmp),replace=[t.id for t in run.sim.rec.tracks])
        case=('trial',12,30 if driver.ped else 38,seed)
        data=run.run_case(case,history,interaction=driver)
    data.update(scene=scene,light=light,horn=horn,seed=seed,config=cfg,choices=driver.log)
    path=out/f'{scene}_{light}_{int(horn)}_{seed}.json'
    path.write_text(json.dumps(data,allow_nan=False))
    return path.stem,data['status']


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--jobs',type=int,default=3)
    cli.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    cli.add_argument('--weight',type=float,default=1.)
    args=cli.parse_args()
    out=run.ROOT/'results_vru'/datetime.now().strftime('horn_%Y%m%d_%H%M%S')
    out.mkdir()
    jobs=list(itertools.product([out],('cross','merge'),LIGHTS,(False,True),args.seeds,
                                [dict(HORN,weight=args.weight)]))
    print(out,len(jobs),flush=True)
    with ProcessPoolExecutor(max_workers=args.jobs,initializer=init) as pool:
        for i,result in enumerate(pool.map(execute,jobs),1):
            if i%5==0 or i==1: print(i,result,flush=True)


if __name__=='__main__':
    main()
