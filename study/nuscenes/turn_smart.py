"""Cache SMART samples using observed history only, with no map neighbours."""
import csv
import os
import sys
import hashlib

import numpy as np
import torch
from torch_geometric.data import HeteroData, Batch

from turn_data import ROOT, OUT, items, sample, truth

sys.path.insert(0,str(ROOT.parents[1]/'mdrive'))
os.environ['MDRIVE_ASSETS']=str(ROOT.parent)
from experiments.smart import TokenProcessor, decoder

N=12


def fingerprint(model):
    h=hashlib.sha256()
    for x in model.state_dict().values():
        h.update(x.detach().cpu().numpy().tobytes())
    return h.hexdigest()


@torch.inference_mode()
def draw(tp, model, track, dims, pedestrian, seed, *, dense=False):
    pose = torch.tensor(track,dtype=torch.float32)
    pos = torch.zeros(2,41,3)
    pos[:,:11,:2] = pose[:,:,:2]
    vel = torch.zeros_like(pos)
    vel[:,1:11] = torch.diff(pos[:,:11],dim=1)*10
    vel[:,0] = vel[:,1]
    heading = torch.zeros(2,41)
    heading[:,:11] = pose[:,:,2]
    valid = torch.zeros(2,41,dtype=torch.bool)
    valid[:,:11] = True
    w,l,h = dims
    shape = torch.tensor([[4.8,2.,1.6],[l,w,h]])[:,None].expand_as(pos).clone()
    raw = dict(type=torch.tensor([0,int(pedestrian)]), category=torch.tensor([6,5]),
               num_nodes=2,av_index=0,shape=shape,valid_mask=valid,position=pos,velocity=vel,heading=heading)
    agents = tp.tokenize_agent({'agent':raw})['agent']
    # A single out-of-range point maintains PyG batch structure without map edges.
    node = dict(num_nodes=1,position=torch.full((1,2),1e4),orientation=torch.zeros(1))
    data = Batch.from_data_list([HeteroData({'agent':agents,'pt_token':node}) for _ in range(N)])
    torch.manual_seed(seed)
    output = model.inference_no_map(data,{'x_pt':torch.zeros(N,128)})
    pred = output['pred_traj']
    assert pred.shape==(2*N,30,2) and torch.isfinite(pred).all()
    if dense:
        return pred[1::2].numpy().copy(),output['pred_head'][1::2].numpy().copy()
    return pred[1::2,4::5].numpy().copy()


def main():
    OUT.mkdir(exist_ok=True)
    tp=TokenProcessor(2048)
    model,count=decoder(tp)
    model.requires_grad_(False)
    assert count==818 and not tp.noise
    digest=fingerprint(model)
    manifest,tracks,paths,labels=[],[],[],[]
    for index,row in enumerate(items()):
        track,rot,origin,info=sample(row['history'])
        if not info['keep']:
            continue
        seed=73000+index
        args=(tp,model,track,row['history'][-1]['wlh'],row['label']=='ped',seed)
        paths.append(draw(*args))
        if len(paths)==1:
            np.testing.assert_array_equal(paths[0],draw(*args))
        tracks.append(track)
        labels.append(truth(row,track,rot,origin))
        manifest.append(dict(**{k:row[k] for k in ('scene','log','fold','first_us','signal','instance','label','category')},
                             seed=seed,**info))
    assert digest==fingerprint(model) and all(p.grad is None for p in model.parameters())
    with (OUT/'selected.csv').open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(manifest[0]))
        out.writeheader()
        out.writerows(manifest)
    np.savez_compressed(OUT/'rollouts.npz',past=tracks,paths=paths,target=labels,frozen=digest)
    print(len(paths),'windows,',N,'paths per window, backbone unchanged',digest)


if __name__=='__main__':
    main()
