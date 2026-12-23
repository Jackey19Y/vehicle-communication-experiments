"""Local, constrained x_start guidance for the Waymo westbound corridor."""
from datetime import datetime
import sys,math
import numpy as np
import sim as s
from diagnose import adjust,conflict

T=np.arange(1,81)*.1

def lane(y,progress):
    return min(range(3),key=lambda i:abs(s.center(progress,i)-y))

def context(own,nb):
    x,y,h,v,w,l=own
    at=-7800-x
    g=lane(y,at)
    stationary=[]
    for X,Y,H,V,W,L in nb.values():
        if V<.35 and 0<x-X<44 and abs(Y-s.center(-7800-X,g))<(w+W)/2+.25:
            stationary.append(x-X-(l+L)/2)
    return g,min(stationary,default=math.inf)

def proposals(own,nb,g,previous,headway=False):
    """Evaluate smooth adjacent-lane projections without a prescribed passing side."""
    x,y,h,v,w,l=own
    at=-7800-x
    options=[]
    for target in range(3):
        if abs(target-g)>1:continue
        for acc in (-2.,-1.,0.,1.,2.):
            # Integrate to a bounded cruise speed, then follow the local map.
            duration=min(2.,max(0.,(12.-v)/acc if acc>0 else v/-acc if acc<0 else 0.))
            elapsed=np.minimum(T,duration)
            ds=v*T+acc*elapsed*(T-.5*elapsed)
            def centerline(group):
                line=s.LINES[group]
                return np.interp(-x+ds,-line[:,0],line[:,1])
            dest=centerline(target)
            # Decay initial lateral offset while following the road curvature.
            Y=dest+(y-s.center(at,target))*np.exp(-(T/1.07)**2)
            X=x-ds
            yaw=np.arctan2(np.gradient(Y),np.gradient(X))
            world=np.column_stack([X,Y,yaw])
            c,q=np.cos(h),np.sin(h)
            local=np.column_stack([c*(X-x)+q*(Y-y),-q*(X-x)+c*(Y-y),np.cos(yaw-h),np.sin(yaw-h)])
            outside=(Y>centerline(0)+.72)|(Y<centerline(2)-.72)
            cost=.6*acc**2-.58*ds[39]+(1.2 if target!=g else 0)
            if previous is not None and previous!=target:cost+=5.
            if outside[:45].any():cost+=1e4
            options.append((target,local,world,cost))
    poses=np.stack([r[2] for r in options])
    scores=np.array([r[3] for r in options])
    for car in nb.values():
        if abs(car[1]-y)>12 and car[3]<.35:continue
        horizon=T<=(5.2 if car[3]<.35 else 4.)
        if headway and car[3]>.35:
            # Penalize a merge behind a moving leader that leaves less than
            # 1.2 s of bumper-to-bumper headway at the end of the transition.
            gap=poses[:,:,0]-(car[0]+car[3]*math.cos(car[2])*T)
            across=np.abs(poses[:,:,1]-(car[1]+car[3]*math.sin(car[2])*T))
            closing_lane=(gap>0)&(across<(w+car[4])/2+.35)&(T>=1.6)&(T<=3.2)
            deficit=np.where(closing_lane,1.2*v+(l+car[5])/2-gap,0.)
            scores+=np.clip(deficit.max(axis=1),0,10)
        # Avoid close longitudinal cuts even when the rectangles barely miss.
        scores+=1e4*(conflict(poses,car,.42)&horizon).any(axis=1)
        scores+=3.*(conflict(poses,car,1.0)&horizon).any(axis=1)
    return options,scores

class Guided:
    def __init__(self,mode,seed):
        self.mode=mode
        self.seed=seed
        self.lock={}
        self.rows=[]
        self.decoder=[]
        self.actions=[]
        self.buffers={}
        self.status={}

    def __call__(self,model,tick,inputs,neighbors,hist):
        assert model.model_type=='x_start' and model.assemble_method=='average'
        candidates={}
        self.status={}
        for i,(r,a,ids) in enumerate(zip(s.FLOW,inputs,neighbors)):
            adjust(a,ids,'fixed')
            own,nb=hist[r][-1]
            g,gap=context(own,nb)
            self.status[r]='Flow'
            if self.mode in ('brake','baseline') or (gap==math.inf and r not in self.lock):continue
            if self.mode in ('queue','spacing') and r not in self.lock:
                # Local confirmation by two close stopped vehicles in the same lane.
                x=own[0]
                if sum(0<x-X<50 and V<.35 and abs(Y-s.center(-7800-X,g))<1.45
                       and abs((x-X)-gap)<9 for X,Y,H,V,W,L in nb.values())<2:
                    continue
            if self.mode=='delayed' and r not in self.lock:
                # Require a persistent obstacle over 0.4 s of local observations.
                if any(not math.isfinite(context(*sample)[1]) for sample in hist[r][-5:]):
                    continue
            options,costs=proposals(own,nb,g,self.lock.get(r),self.mode=='spacing')
            if costs.min()>5000:
                self.status[r]='waiting'
                continue
            candidates[i]=(options,costs)
        # First denoised estimate supplies the trajectory prior. Guide the subsequent
        # midpoint solver updates in physical units then transform back to model units.
        step=[0]
        picked={}
        norm=model.data_processor.state_normalizer
        def correct(module,args,pred):
            t=float(args[1].flatten()[0])
            step[0]+=1
            assert pred.shape==(3,7,20,4)
            z=pred.clone()
            for i,(options,costs) in candidates.items():
                r=s.FLOW[i]
                raw=norm.inverse(pred[i]).numpy()
                if i not in picked:
                    prior=np.concatenate([raw[0],raw[1,10:],raw[2,10:]])
                    errors=np.array([np.mean((local[:40,:2]-prior[:,:2])**2) for _,local,_,_ in options])
                    score=costs+.055*np.minimum(100,errors)
                    idx=int(np.argmin(score))
                    target,local,_,_=options[idx]
                    self.lock[r]=target
                    self.status[r]='guided'
                    chunks=np.stack([local[j:j+20] for j in range(0,70,10)])
                    picked[i]=norm(s.torch.tensor(chunks,dtype=pred.dtype))
                    self.rows.append(dict(tick=tick,role=r,lane=target,cost=score[idx],feasible=int((costs<5000).sum())))
                    self.buffers[f'{tick}_{r}']=local
                blend=.77
                z[i]=pred[i].lerp(picked[i],blend)
                self.decoder.append(dict(tick=tick,role=r,iteration=step[0],time=t,blend=blend,
                    correction_m=float((z[i,:,:,:2]-pred[i,:,:,:2]).norm(dim=-1).mean()*20)))
            return z
        hook=model.model_decoder.register_forward_hook(correct) if candidates else None
        try:
            p=s.predict(model,inputs,self.seed+tick//4)
        finally:
            if hook is not None:hook.remove()
        if candidates:assert step[0]==8
        return p

    def guard(self,tick,r,obs,a):
        # Restrict acceleration only. Steering always tracks the sampled Flow path.
        own,nb=obs
        x,y,h,v,w,l=own
        state=self.status[r]
        cap=2.
        g=lane(y,-7800-x)
        lateral=y-s.center(-7800-x,g)
        for X,Y,H,V,W,L in nb.values():
            if X>=x:continue
            other_lateral=Y-s.center(-7800-X,g)
            if abs(other_lateral-lateral)>(w+W)/2+.26:continue
            gap=x-X-(L+l)/2
            leader=max(0.,-V*math.cos(H))
            # Brake when the stopping envelope is approached, also if merging fails.
            usable=gap-2.-.25*v
            closing=max(0.,v-leader)
            if usable<closing**2/7.+1. or (state=='waiting' and leader<.35 and gap<25):
                cap=min(cap,-min(6.,max(.5,closing**2/(2*max(.1,usable)))))
            if gap<=2.6 and leader<.35:cap=-6.
            # Prevent creeping back into a stationary queue after braking.
            if gap<8. and leader<.6 and v<1.5:cap=min(cap,-2.)
        if self.mode in ('baseline','only'):cap=2.
        final=max(-v*20,min(a,cap))
        self.actions.append(dict(tick=tick,role=r,state=state,requested=a,cap=cap,applied=final))
        return final,'brake' if final<a-1e-6 else state

def trial(out,model,hist,case,seed):
    policy=Guided(case,seed)
    name=case if seed==42 else f'{case}_{seed}'
    s.run(name,out,hist,model,policy,guard=policy.guard)
    for k,rows in [('choice',policy.rows),('ode',policy.decoder),('guard',policy.actions)]:
        if rows:s.write(out,name+'_'+k,rows)
    if policy.buffers:np.savez_compressed(out/(name+'_references.npz'),**policy.buffers)

if __name__=='__main__':
    out=s.HERE.parents[1]/'results_bypass'/('guided_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    out.mkdir()
    print(out)
    history=s.prepare(out)
    model=s.load()
    (out/'settings.txt').write_text("hooks = x_start, projection blend = 0.77, horizon = 8s, westbound corridor only\n")
    for label in sys.argv[1:] or ('guided','brake','only','baseline','guided_7','guided_21','guided_73','guided_123'):
        mode,_,seed=label.partition('_')
        assert mode in ('guided','brake','only','baseline','delayed','queue','spacing')
        trial(out,model,history,mode,int(seed or 42))
