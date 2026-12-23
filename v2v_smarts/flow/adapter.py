from pathlib import Path
import sys, time
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'upstream'))
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from flow_planner.data.dataset.nuplan import NuPlanDataSample

def load():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    cfg=OmegaConf.load(HERE/'model_config.yaml')
    cfg.device='cpu'
    cfg.data={'dataset':{'train':{'future_downsampling_method':'uniform','predicted_neighbor_num':0}}}
    model=instantiate(cfg.model,device='cpu')
    state=torch.load(HERE/'model.pth',map_location='cpu',weights_only=True)
    print(model.load_state_dict({k.removeprefix('module.'):v for k,v in state.items()},strict=True))
    print('parameters',sum(p.numel() for p in model.parameters()))
    return model.eval()

@torch.inference_mode()
def plan(model,x,v,history,seed):
    z=torch.zeros
    ego=z(1,16);ego[0,2]=1;ego[0,4]=v
    past=z(1,21,14);neighbors=z(1,32,21,11)
    for j,(cx,cv,bx,bv,width,length) in enumerate(reversed(history[-21:])):
        past[0,-1-j,:6]=torch.tensor([cx-x,0,1,0,cv,0])
        neighbors[0,0,-1-j]=torch.tensor([bx-x,0,1,0,bv,0,width,length,1,0,0])
    lanes=z(1,70,20,12);speed=z(1,70,1)
    routes=z(1,25,20,12);rs=z(1,25,1)
    idx=0;ri=0
    for y,limit in [(0,20),(3.2,13.89),(-3.2,13.89)]:
        for start in range(0,240,40):
            lane=lanes[0,idx]
            lane[:,0]=torch.linspace(start-x,start+40-x,20)
            lane[:,1]=y;lane[:-1,2]=40/19
            lane[:,5]=1.6;lane[:,7]=-1.6;lane[:,11]=1
            speed[0,idx]=limit
            if not y and start+40>x:
                routes[0,ri]=lane;rs[0,ri]=limit;ri+=1
            idx+=1
    sample=NuPlanDataSample(batched=True,ego_current=ego,ego_past=past,neighbor_past=neighbors,
        lanes=lanes,lanes_speedlimit=speed,lanes_has_speedlimit=speed>0,
        routes=routes,routes_speedlimit=rs,routes_has_speedlimit=rs>0,map_objects=z(1,5,10))
    torch.manual_seed(seed)
    pred=model(sample,mode='inference',use_cfg=True,cfg_weight=1.)[0,0]
    assert pred.shape==(80,4) and torch.isfinite(pred).all()
    return pred.tolist()

if __name__=='__main__':
    model=load()
    for bv in (18.,0.):
        start=time.perf_counter()
        path=plan(model,26.,18.,[(26-1.8*i,18,41.68-bv*.1*i,bv,1.47,3.68) for i in range(20,-1,-1)],42)
        print(bv,path[:2],path[9],path[-1],time.perf_counter()-start)
