"""Paired F3 ablation on the direct Waymo experiment. No edits to upstream code."""
import sys
from pathlib import Path
import numpy as np
import sim as s
from direct import Direct, Geometry, waymo_map, infer, centers

BASE=s.HERE.parents[1]/'results_bypass'/'direct_20261221_161810'
SEEDS=(42,7,21,73,123)

class Paired(Direct):
    def __call__(self,model,tick,inputs,neighbors,hist):
        # Keep batch dimensions identical to the archived experiments. The third
        # example in a two-car run is a discarded duplicate, never a SMARTS car.
        assert len(inputs)==len(s.FLOW)
        batch=inputs if len(inputs)==3 else [*inputs,inputs[1]]
        pred=infer(model,batch,self.seed+tick//4,False)[:len(inputs)].copy()
        self.raw[str(tick)]=pred
        if tick in (40,60,100,120):
            for k in inputs[0]:
                self.examples[f'{tick}_{k}']=np.stack([a[k] for a in inputs])
        return centers(pred,self.geom)

def main(out):
    history=s.prepare(out)
    model=s.load()
    model.flow_ode.cfg_weight=model.cfg_weight=1.
    road=waymo_map(s.rec,[k for group in s.GROUPS for k in group])
    def run(mode,seed,prefix=''):
        name=prefix+mode+('' if seed==42 else '_'+str(seed))
        p=Paired(road,Geometry(),False,seed)
        p.mode=mode
        s.run(name,out,history,model,p,encoder=p.encode)
        for part,data in [('raw',p.raw),('inputs',p.examples)]:
            np.savez_compressed(out/(name+'_'+part+'.npz'),**data)
        print('FINISHED',name,flush=True)
    # Check that a dummy third inference slot cannot change either output.
    for mode in ('direct','midpoint'):
        with np.load(BASE/(mode+'_inputs.npz')) as a, np.load(BASE/(mode+'_raw.npz')) as raw:
            for t in (40,60,100,120):
                pre=f'{t}_'
                xs=[{k[len(pre):]:a[k][i] for k in a.files if k.startswith(pre)} for i in (0,1)]
                y=infer(model,[*xs,xs[1]],42+t//4,False)
                np.testing.assert_array_equal(y[:2],raw[str(t)][:2])
    print('Batch invariance verified on 8 saved batches.')
    init,flow=s.INIT,s.FLOW
    try:
        s.INIT={k:v for k,v in init.items() if k!='F3'}
        s.FLOW=('F1','F2')
        for seed in SEEDS:
            for mode in ('direct','midpoint'):
                run(mode,seed)
    finally:
        s.INIT,s.FLOW=init,flow
    for mode in ('direct','midpoint'):
        run(mode,42,'recheck_')
        with np.load(out/('recheck_'+mode+'_raw.npz')) as a,np.load(BASE/(mode+'_raw.npz')) as b:
            for k in b.files:np.testing.assert_array_equal(a[k],b[k])
        print('Reproduced original',mode,'all 35 planning steps.')
if __name__=='__main__':
    main(Path(sys.argv[1]))
