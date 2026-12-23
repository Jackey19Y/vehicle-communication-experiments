"""Small turn-conditioned adapter on frozen SMART samples."""
import csv
import numpy as np
import torch
from torch import nn
from turn_data import OUT

torch.set_num_threads(1)


def features(past, paths, is_ped):
    # All coordinates are in the last observed ego frame. Compare proposals with CV.
    current = past[:, :, -1, :2]
    velocity = current-past[:, :, 0, :2]
    times = torch.arange(1,7).float()*.5
    cv = current[:,:,None]+times[None,None,:,None]*velocity[:,:,None]
    residual = paths-cv[:,1,None]
    sep = (paths-cv[:,0,None]).norm(dim=-1)
    summary = torch.cat([current[:,1]/20,velocity.flatten(1)/10,is_ped[:,None]],1)
    return torch.cat([summary[:,None].expand(-1,paths.shape[1],-1),
                      residual[:,:,2]/3,residual[:,:,-1]/6,sep.amin(2,keepdim=True)/10],2)


class TurnAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Embedding(3,3)
        self.score = nn.Sequential(nn.Linear(15,8),nn.Tanh(),nn.Linear(8,1,bias=False))

    def forward(self,feat,signal):
        code = self.encoder(signal)[:,None].expand(-1,feat.shape[1],-1)
        return self.score(torch.cat([feat,code],2)).squeeze(-1)


def train(x,signals,teacher):
    torch.manual_seed(73)
    model = TurnAdapter()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.015,weight_decay=.02)
    for _ in range(50):
        logp = model(x,signals).log_softmax(1)
        loss = -(teacher*logp).sum(1).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert torch.isfinite(loss)
    return model.eval()


def table(name,records):
    with (OUT/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    with (OUT/'selected.csv').open() as f:
        rows=list(csv.DictReader(f))
    data=np.load(OUT/'rollouts.npz')
    past,paths,gt=[torch.Tensor(data[k]) for k in ('past','paths','target')]
    assert len(rows)==len(gt)==len(paths)
    ped=torch.Tensor([r['label']=='ped' for r in rows])
    x=features(past,paths,ped)
    signals=torch.tensor([['none','left','right'].index(r['signal']) for r in rows])
    logs=np.array([r['log'] for r in rows])
    folds=np.array([int(r['fold']) for r in rows])
    errors=(paths-gt[:,None]).norm(dim=-1)
    teacher=(-errors.mean(-1)/.5).softmax(1)
    scores={'smart':torch.full_like(teacher,1/paths.shape[1])}
    for name,codes in [('blind',torch.zeros_like(signals)),('turn',signals)]:
        probs=torch.full_like(teacher,float('nan'))
        for fold in range(5):
            test=folds==fold
            assert test.any() and not set(logs[test]).intersection(logs[~test])
            model=train(x[~test],codes[~test],teacher[~test])
            with torch.no_grad():
                probs[test]=model(x[test],codes[test]).softmax(1)
        assert torch.isfinite(probs).all()
        scores[name]=probs
        final=train(x,codes,teacher)
        checkpoint=OUT/(name+'.pt')
        torch.save(dict(weights=final.state_dict(),backbone=str(data['frozen']),
                        signal_vocab=['none','left','right'],mode=name),checkpoint)
        check=TurnAdapter()
        check.load_state_dict(torch.load(checkpoint,weights_only=True)['weights'],strict=True)
        torch.testing.assert_close(final(x,codes),check(x,codes))
    # Score the distribution over physically generated paths, not the averaged trajectory.
    for name,probs in scores.items():
        for key,err in [('ade',errors.mean(-1)),('fde',errors[:,:,-1])]:
            for row,value in zip(rows,(probs*err).sum(1).tolist()):
                row[name+'_'+key]=value
    np.savez_compressed(OUT/'oof_probs.npz',**{k:v.numpy() for k,v in scores.items()})
    table('predictions.csv',rows)
    results=[]
    for label in ['all','ped','vehicle']:
        for mode in ['signal','control']:
            selected=[r for r in rows if (label=='all' or r['label']==label)
                      and (r['signal']=='none')==(mode=='control')]
            _,idx=np.unique([r['log'] for r in selected],return_inverse=True)
            counts=np.bincount(idx)
            boot=np.random.default_rng(42).integers(len(counts),size=(3000,len(counts)))
            stats=dict(label=label,mode=mode,n=len(selected),logs=len(counts))
            for metric in ['ade','fde']:
                vals=np.array([[r[name+'_'+metric] for name in scores] for r in selected])
                for name,v in zip(scores,vals.mean(0)):
                    stats[name+'_'+metric]=v
                changes=np.bincount(idx,weights=vals[:,2]-vals[:,1])
                delta=changes[boot].sum(1)/counts[boot].sum(1)
                stats[metric+'_delta']=changes.sum()/len(vals)
                stats[metric+'_lo'],stats[metric+'_hi']=np.quantile(delta,[.025,.975])
            results.append(stats)
            print(label,mode,len(selected),len(counts),*[round(v,5) for v in list(stats.values())[4:]])
    table('scores.csv',results)


if __name__=='__main__':
    main()
