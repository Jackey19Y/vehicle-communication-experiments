"""Seven concrete parameter settings used as falsifying witnesses.
Evaluated with Arb, exactly specified decimals, and the given causal menu.
This implementation uses the original vector field independently of the
quadratic propagation. There is no nonlinear numerical optimization here.
"""
from src.box import R,dt,ZERO
from src.gradient import actor,schedule
from itertools import product
PAIR={'alias':(('4.55','1.3'),('5','1.5')),
      'hard':(('3.615','1.3'),('4.324','1.5')),
      'convex':(('4.15','1.3'),('5.8','1.5'),('7','1.3'))}
PATHS=list(product(['-.08','0','.08'],repeat=2))
def roll(theta,path,g=65,vl=16):
    pars=tuple(R(x) for x in theta)
    def transition(x,v,i,p):
        E,L=schedule(p,i,R(str(g)),R(str(vl)))
        if i<40:
            t=i*dt-i//20
            e,y,ve,ae=E
            E=e,y-R('.35')*16*R(path[i//20])*t*t*(1-t)**2,ve,ae
        a=actor(v,x,pars,E,False).min(actor(v,x,pars,L,False))
        vn=v+dt*a
        return x+(v+vn)*dt/2,vn
    x,v=ZERO,R(16)
    obs=[]
    for i in range(40):
        x,v=transition(x,v,i,0)
        if (i+1)%10==0:obs.append(v)
    def end(p):
        xx,vv=x,v
        for i in range(40,80):xx,vv=transition(xx,vv,i,p)
        return xx
    h,p=end(0),end(1)
    final=R('73.4')
    return obs,h-p,final-h,final-p

def dist(u,v):
    return sum(((a-b)*10)**2 for a,b in zip(u,v)).sqrt()
def cdf(x):
    return (-x/R(2).sqrt()).erfc()/2
def quantile(p):
    return R(2).sqrt()*(1-2*p).erfinv()
