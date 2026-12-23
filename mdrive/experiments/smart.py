"""One-block mechanism check on a *synthetic* straight road, not nuPlan validation.
Use the public SMART decoder and its actual top-5 law, not sampled rollouts.
No pre-compiled features or previous model process needed. External assets optional.
"""
from pathlib import Path
import hashlib
import os,sys,json,math
import numpy as np
import torch
from easydict import EasyDict
from torch_geometric.data import HeteroData
torch.set_num_threads(1)
torch.manual_seed(487)
REV="42e658542b03dd14e1c36c63e214994e4b8c7b36"
assets=Path(os.getenv("MDRIVE_ASSETS","../study"))
root=assets/("SMART-"+REV)
ckpt=assets/"sources/bosch.ckpt"
for p,h in [(ckpt,"7c58228dd2cca3b6b5151990ec111fe79ea62fb931fa961d88a868c2ec8c66fa"),
    (root/"smart/tokens/cluster_frame_5_2048.pkl","90f727d4753e576bd0f1f13dd64336cd0d16419e98fd06b8900df50611ccf800"),
    (root/"smart/tokens/map_traj_token5.pkl","efc4aa79d57cd60aba257bbb2cc2262e13043d545f5e02d9b483a5c1d1926d8a")]:
    if hashlib.sha256(p.read_bytes()).hexdigest()!=h:
        raise ValueError("asset mismatch: "+str(p))

sys.path.insert(0,str(root))
from smart.modules import SMARTDecoder
from smart.datasets.preprocess import TokenProcessor

def decoder(tp):
    with torch.serialization.safe_globals([EasyDict]):
        state=torch.load(ckpt,map_location="cpu",weights_only=True)
    cfg=state['hyper_parameters']['model_config']
    m={k:cfg[k] for k in ['dataset','input_dim','hidden_dim','num_historical_steps',
        'num_freq_bands','num_heads','head_dim','dropout','token_size']}
    m.update({k:cfg['decoder'][k] for k in ['pl2pl_radius','time_span','pl2a_radius','a2a_radius',
        'num_map_layers','num_agent_layers']})
    tokens={'token':tp.trajectory_token,'token_all':tp.trajectory_token_all,'traj':None}
    model=SMARTDecoder(**m,token_data=tokens,
        map_token={'traj_src':torch.from_numpy(tp.map_token['traj_src']).float()})
    keys={k.removeprefix('encoder.'):v for k,v in state['state_dict'].items()}
    model.load_state_dict(keys,strict=True)
    return model.eval(),len(keys)

def road(tp):
    # Three ideal parallel lanes. Both boundaries are marked dashed,
    # with centerline and lane codes from the Bosch nuPlan interface.
    xs=torch.arange(-60.,86.)
    yy=[-3.6,0.,3.6]
    pts=[]; q=[]; idx=[]
    for i,y in enumerate(yy):
        for dy,code in [(1.8,0),(-1.8,0),(0.,11)]:
            pts.append(torch.stack([xs,torch.full_like(xs,y+dy)],dim=1))
            q.extend([code]*len(xs));idx.extend([i]*len(xs))
    data={'map_polygon':{'type':torch.zeros(3,dtype=torch.long),
                         'light_type':torch.full((3,),3,dtype=torch.long),'num_nodes':3},
          'map_point':{'type':torch.tensor(q),'position':torch.cat(pts),
                       'orientation':torch.zeros(len(q))},
          ('map_point','to','map_polygon'):{'edge_index':torch.stack([torch.arange(len(q)),torch.tensor(idx)])}}
    return tokenize_graph(tp,data)

def tokenize_graph(tp,data):
    d=tp.tokenize_map(data)
    # Only retain the tensors the stock decoder reads. In eval mode with
    # mask_pt=False the map prediction masks do not affect x_pt.
    ms=d['map_save'];pt=d['pt_token'];n=pt['num_nodes']
    loc=ms['traj_pos'].float();theta=ms['traj_theta'].float()
    cs,sn=theta.cos(),theta.sin()
    rot=torch.stack([cs,-sn,sn,cs],1).reshape(n,2,2)
    local=torch.bmm(loc-loc[:,:1],rot)
    tok=torch.from_numpy(tp.map_token['traj_src']).float()[:,[0,5,10]]
    pt.update({'token_idx':torch.sum((tok[None]-local[:,None])**2,dim=(-2,-1)).argmin(1),
               'position':loc[:,0].contiguous(),'orientation':theta,
               'pt_valid_mask':torch.ones(n,dtype=torch.bool),'pt_target_mask':torch.zeros(n,dtype=torch.bool),
               'pt_pred_mask':torch.zeros(n,dtype=torch.bool)})
    return {'map_polygon':d['map_polygon'],'pt_token':pt,('pt_token','to','map_polygon'):{
        'edge_index':torch.stack([torch.arange(n),ms['pl_idx_list'].long()])}}

def history(tp,dose,context):
    # Row 0: mainline target, 1: its leader, 2: ego on a parallel lane.
    # Manipulate ego history only. Background trajectories remain fixed.
    t=torch.arange(-10,1)/10.
    p=torch.zeros((3,16,3));v=torch.zeros_like(p)
    speed=14.
    gap,vL={'open':(40.,14.),'close':(20.,12.)}[context]
    for i,(s,u) in enumerate([(0.,speed),(gap,vL),(12.,speed)]):
        p[i,:11,0]=s+u*t;v[i,:11,0]=u
    p[2,:11,1]=-3.6+dose*1.6*(1+torch.cos(math.pi*t/2))/2
    v[2,:11,1]=-dose*1.6*(math.pi/4)*torch.sin(math.pi*t/2)
    valid=torch.zeros((3,16),dtype=torch.bool);valid[:,:11]=True
    a={'type':torch.zeros(3,dtype=torch.long),'av_index':2,
       'category':torch.tensor([5,5,6]),'position':p,'velocity':v,
       'shape':torch.tensor([4.8,2.,1.6]).expand(3,16,3).clone(),
       'heading':torch.atan2(v[:,:,1],v[:,:,0]),'valid_mask':valid,'num_nodes':3}
    return tp.tokenize_agent({'agent':a})['agent']

@torch.inference_mode()
def run():
    tp=TokenProcessor(2048)
    model,nkeys=decoder(tp)
    assert not model.map_encoder.mask_pt and not tp.noise and model.agent_encoder.beam_size==5
    m=road(tp)
    mapenc=model.map_encoder(HeteroData(m))
    logits=[]
    handle=model.agent_encoder.token_predict_head.register_forward_hook(lambda net,args,x:logits.append(x[0].double().clone()))
    def single(u,c):
        a=history(tp,u,c)
        data=HeteroData({**m,'agent':a})
        output=model.inference_no_map(data,mapenc)
        scores=logits.pop().float().softmax(0)
        vals,ids=scores.topk(5)
        probs=vals.double()/vals.double().sum()
        # Exactly integrate the post-truncation next-block law. At the last
        # frame the upstream decoder uses token['veh'], not token_all['veh'].
        last=torch.from_numpy(tp.trajectory_token['veh']).float()[ids].mean(1)
        th=a['token_heading'][0,1]
        longitudinal=a['token_pos'][0,1,0]+last[:,0]*th.cos()-last[:,1]*th.sin()
        choice=output['next_token_idx'][0,0]
        assert choice in ids
        assert abs(float(output['pred_traj'][0,4,0])-float(longitudinal[ids==choice][0]))<1e-5
        mu=float(probs@longitudinal.double())
        sd=float(torch.sqrt(probs@(longitudinal.double()-mu).square()))
        return dict(u=u,context=c,ego_code=a['token_idx'][2,:2].tolist(),
                    support=ids.tolist(),prob=probs.tolist(),endpoint=longitudinal.tolist(),
                    x_mean=mu,x_sd=sd,top5_mass=float(vals.sum()))
    rows=[]
    for c in ['open','close']:
        base=single(0.,c)
        assert base==single(0.,c)
        for u in [0.,.25,.5,.75,1.]:
            r=single(u,c) if u else dict(base)
            r['extra_shortfall_cm']=100*(base['x_mean']-r['x_mean'])
            r['sd_cm']=100*r['x_sd']
            rows.append(r)
            print(c,u,r['ego_code'],'delta_cm %.4f sd_cm %.4f top5_mass %.3f'%
                  (r['extra_shortfall_cm'],r['sd_cm'],r['top5_mass']))
    handle.remove()
    out=dict(conditions="Synthetic parallel lanes, one 0.5s conditional block, no closed loop",
             loaded_tensors=nkeys,aa_identical=True,rows=rows)
    print("Strict state dict:",nkeys,"entries; A/A matched")
    Path('results/smart.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=="__main__":
    run()
