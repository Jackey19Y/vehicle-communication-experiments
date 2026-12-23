"""Six illustrative situations. See sanity_plan.md; no randomized rollouts."""
import json
from itertools import product
from pathlib import Path
import numpy as np
from src.bound import power
from src.mridm import brake
from src.hulls import sandwich,projection
from experiments.witness import smooth
paths=list(product([-.08,0.,.08],repeat=2))
types=list(product([3,5,7],[1.3,1.5]))

def trial(gap,vl,driver,path,press):
    z,T=driver
    dt=.05; ve=v=16.;ge=12.;gl=gap
    obs=[];s=0.;clear=float('inf')
    for i in range(80):
        t=i*dt
        if i<40:
            m=i//20;u=t-m
            y=3.6-.35*(m+smooth(u)+16*path[m]*u*u*(1-u)**2)
            ae=al=0.
        else:
            y=2.9-(1.1*smooth((t-2)/2) if press else 0.)
            ae=-1.3;al=1.6
        b=max(brake(gl,0.,v,vl,al=al,T=T),brake(ge,y,v,ve,z,al=ae,T=T))
        ge+=(ve-v)*dt+.5*(ae+b)*dt*dt;gl+=(vl-v)*dt+.5*(al+b)*dt*dt
        s+=v*dt-.5*b*dt*dt
        ve+=ae*dt;v-=b*dt;vl+=al*dt
        clear=min(clear,gl-ge-4.8,ge)
        if (i+1)%10==0 and i<40:obs.append(v)
    return obs,s,clear

def case(gap,vl):
    means=[];qs=[];minimum=float('inf')
    for p in paths:
        t=[];q=[]
        for z in types:
            obs,s0,c=trial(gap,vl,z,p,False)
            obs2,s1,cc=trial(gap,vl,z,p,True)
            assert obs==obs2
            t.append(obs);q.append(s0-s1);minimum=min(minimum,c,cc)
        means.append(t);qs.append(q)
    m=np.asarray(means)
    for a in [0,3,6]:
        assert np.all(m[a:a+3,:,:2]==m[a,:,:2])
    q=np.asarray(qs)
    cls=np.where(q<=.1,0,np.where(q>=.25,1,2))
    A,B=cls[4]==0,cls[4]==1
    report=dict(gap=gap,speed=vl,min_net_distance=minimum,
                q_at_reference=qs[4],counts=[int((cls[4]==k).sum()) for k in [0,1,2]],
                label_changes=int((cls!=cls[4]).sum()),comparisons=8*len(types),
                largest_q_change=float(abs(q-q[4]).max()),q=qs,means=means)
    if not A.any() or not B.any():
        report['status']='NA';return report
    # Common translation has no effect on separation.
    base=m[:,0:1,:]
    lo=(m-base)[:,A,:];hi=(m-base)[:,B,:]
    sol=sandwich(lo/.1,hi/.1)
    sol['pair']=[types[np.flatnonzero(A)[sol['i']]],types[np.flatnonzero(B)[sol['j']]]]
    sol['offset_orig']=float(np.array(sol['all_paths'][sol['path']]['dir'])@base[sol['path'],0]/.1+
                             sol['all_paths'][sol['path']]['offset'])
    best=sol['all_paths'][sol['path']]['D']
    report['bounds_at_other_sd']={str(std):[power(.1*best/std,.05),power(.1*sol['top_D']/std,.05)]
                                  for std in [.05,.2]}
    report['fit']=sol
    report['static']=[power(x['D'],.05) for x in sol['all_paths']]
    report['best_final_only']=max(power(projection(a[:,[-1]]/.1,b[:,[-1]]/.1)['D'],.05)
                                  for a,b in zip(lo,hi))
    report['status']='yes' if sol['achievable']>=.9 else ('no' if sol['ceiling']<.9 else 'unknown')
    return report

def run():
    rows=[]
    for gap,vl in product([36.,41.,46.],[10.75,11.25]):
        s=case(gap,vl);rows.append(s)
        print(gap,vl,s['status'],s['counts'],np.round(s['q_at_reference'],3),
              'label changes',s['label_changes'],'max change',round(s['largest_q_change'],4))
        if 'fit' in s:
            r=s['fit']
            print('  late mid early lastOnly  [lower upper] bestPath',
                  np.round([*(s['static'][i] for i in [0,4,8]),s['best_final_only'],
                            r['achievable'],r['ceiling']],4),paths[r['path']],r['pair'])
    Path('results/sanity.json').write_text(json.dumps(dict(paths=paths,drivers=types,cases=rows),indent=2)+'\n')

if __name__=='__main__':run()
