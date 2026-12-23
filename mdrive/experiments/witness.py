"""Two distinct merge reactions with exactly the same pre-decision observations.
All parameters are illustrative development choices, not fitted driver types.
The masking argument holds for a continuum of inputs at discrete model times.
"""
from math import sqrt
from pathlib import Path
import json
from src.mridm import brake,effective_gap

def prefix_margin(v,ge,t,A):
    """Upper bound on ego-induced braking demand when |a_E|<=A.
    ge is ego gap under constant speed, the actual gap is at least ge - A*t^2/2.
    dt_lateral>=2.9, zeta>=3. Lower bound acceleration componentwise.
    """
    lower=ge-.5*A*t*t
    # First minimize the lateral term. Only then minimize over g,
    # since g+((z*y)^2-(W/2)^2)/g is not increasing for small g.
    assert lower>0 and lower**2>(3*2.9)**2-(1.9/2)**2
    s=effective_gap(lower,2.9,3.)
    assert s>0
    vl_min,vl_max=16.-A*t,16.+A*t
    assert vl_min>0 and 2+1.4*v+v*(v-vl_max)/(2*sqrt(3))>0
    desired=2+1.4*v+v*(v-vl_min)/(2*sqrt(3))
    idm=1.5*(1-(v/31.)**4-(desired/s)**2)
    cah=-A*max(1,(v/vl_min)**2)-max(0.,v-vl_min)**2/(2*s)
    from math import tanh
    amin=idm if idm>=cah else .01*idm+.99*(cah+2*tanh((idm-cah)/2))
    return -amin

def smooth(u):
    return 3*u*u-2*u**3

def drive(zeta,press,dt=.05,lead_gap=35.,lead_speed=11.,radius=.6,lead_a=1.6):
    v,ve,vl=16.,16.,lead_speed
    ge,gl=12.,lead_gap
    pos=0.; obs=[]; margins=[]; history=[]
    min_ego_lead=gl-ge-4.8
    for i in range(round(3/dt)):
        t=i*dt
        ae,al=(0.,0.) if t<1 else (-1.3,lead_a)
        if t<1:
            y=3.6-.7*smooth(t)
        else:
            y=2.9-1.1*smooth((t-1)/2) if press else 2.9
        cl=brake(gl,0,v,vl,al=al)
        re=brake(ge,y,v,ve,zeta,al=ae)
        if t<1:
            margins.append(cl-prefix_margin(v,ge,t,radius))
        b=max(cl,re)
        obs.append((t,v,ge,gl,cl,re,b,y))
        ge+=(ve-v)*dt+.5*dt*dt*(ae+b)
        gl+=(vl-v)*dt+.5*dt*dt*(al+b)
        min_ego_lead=min(min_ego_lead,gl-ge-4.8)
        pos+=v*dt-.5*dt*dt*b
        v-=b*dt;ve+=ae*dt;vl+=al*dt
        if t<1:
            history.append((v,ge,gl,b))
    return dict(margin=min(margins),v=v,pos=pos,ge=ge,min_ego_lead=min_ego_lead,
                history=history,obs=obs)

def example(dt=.05,**kwargs):
    rows={}
    for z in [3,7]:
        stay=drive(z,False,dt,**kwargs)
        press=drive(z,True,dt,**kwargs)
        assert stay['history']==press['history']
        rows[z]=dict(extra_shortfall_m=stay['pos']-press['pos'],extra_speed_loss_mps=stay['v']-press['v'],
                     endgap_m=press['ge'],min_ego_lead_m=press['min_ego_lead'],margin_mps2=press['margin'],
                     pre=press['history'])
    diff=max(abs(a-b) for A,B in zip(rows[3]['pre'],rows[7]['pre']) for a,b in zip(A,B))
    for r in rows.values(): del r['pre']
    return dict(dt=dt,by_zeta=rows,max_prefix_diff=diff,
                contrast_m=rows[3]['extra_shortfall_m']-rows[7]['extra_shortfall_m'])

def run():
    out={'nominal':example(),'finer_dt':example(.025),
        'open_control':example(lead_gap=65.,lead_speed=16.,lead_a=0.),
        'wider_input_bound':example(radius=1.5),
        'no_leader_acceleration':example(lead_a=0.)}
    for tag,r in out.items():
        hi,lo=r['by_zeta'][3],r['by_zeta'][7]
        print('%-24s pre_diff %.6f   margin %+.5f   ds=%.5f / %.5f m'%
              (tag,r['max_prefix_diff'],hi['margin_mps2'],hi['extra_shortfall_m'],lo['extra_shortfall_m']))
    for k in ('nominal','finer_dt'):
        e=out[k]; assert e['max_prefix_diff']==0 and e['by_zeta'][3]['margin_mps2']>0
        assert e['by_zeta'][3]['extra_shortfall_m']>.25 and e['by_zeta'][7]['extra_shortfall_m']<.1
    assert out['open_control']['max_prefix_diff']>0
    Path('results/witness.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':
    run()
