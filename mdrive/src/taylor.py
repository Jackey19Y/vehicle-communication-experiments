"""First-order Taylor models with a common 2-D parameter and Arb remainders.
Only for the fixed illustrative schedule in gradient.schedule. Different cells
can use different coefficients. No fit or sampling over arbitrary driver laws.
"""
from src.box import R,ZERO,dt,accel,cool,v0,coef,W,pair
from src.gradient import schedule,actor
ONE=R(1)
UNIT=(-ONE).union(ONE)
POS=ZERO.union(ONE)
def sq(p):
    return (p.abs_lower()**2).union(p.abs_upper()**2)
class Tm:
    __slots__=('c','z','t','r')
    def __init__(self,c,z=ZERO,t=ZERO,r=ZERO):
        self.c,self.z,self.t,self.r=c,z,t,r
    def dev(self):
        return UNIT*(abs(self.z)+abs(self.t)) + self.r
    def rng(self):
        return self.c+self.dev()
    def linear(self):
        return Tm(self.c,self.z,self.t)
    def __add__(s,o):
        if isinstance(o,Tm):return Tm(s.c+o.c,s.z+o.z,s.t+o.t,s.r+o.r)
        return Tm(s.c+o,s.z,s.t,s.r)
    __radd__=__add__
    def __neg__(s):return Tm(-s.c,-s.z,-s.t,-s.r)
    def __sub__(s,o):
        if isinstance(o,Tm):return Tm(s.c-o.c,s.z-o.z,s.t-o.t,s.r-o.r)
        return Tm(s.c-o,s.z,s.t,s.r)
    def __rsub__(s,o):return (-s)+o
    def __mul__(s,o):
        if not isinstance(o,Tm):return Tm(s.c*o,s.z*o,s.t*o,s.r*o)
        return Tm(s.c*o.c,s.c*o.z+s.z*o.c,s.c*o.t+s.t*o.c,
                  s.c*o.r+s.r*o.c+s.dev()*o.dev())
    __rmul__=__mul__
    def rec(s):
        d=s.dev()
        assert s.c+d>0
        a=ONE/s.c;b=a*a
        return Tm(a,-b*s.z,-b*s.t,b*(-s.r+sq(d)/(s.c+d)))
    def __truediv__(s,o):
        return s*(o.rec() if isinstance(o,Tm) else ONE/o)
    def __rtruediv__(s,o):return s.rec()*o
    def sqrt(s):
        a=s.c.sqrt();d=s.dev()
        assert s.c+d>0
        b=ONE/(2*a)
        return Tm(a,b*s.z,b*s.t,b*(s.r-sq(d)/sq((s.c+d).sqrt()+a)))
    def square(s):
        return Tm(s.c*s.c,2*s.c*s.z,2*s.c*s.t,2*s.c*s.r+sq(s.dev()))
    def relu2(s):
        if s.rng()<=0:return Tm(ZERO)
        if s.rng()>=0:return s.square()
        a=s.c.max(ZERO)
        return Tm(a*a,2*a*s.z,2*a*s.t,2*a*s.r+POS*sq(s.dev()))
    def minimum(s,t):
        if t.c<s.c:s,t=t,s
        a=t.linear()-s.linear()
        return Tm(s.c,s.z,s.t,s.r.min(a.rng()+t.r))
def model_mix(i,c):
    d=i-c
    h=(d.c.min(ZERO)/2).tanh()
    val=i.c+cool*(2*h-d.c.min(ZERO))
    f=cool*h*h
    lo,hi=d.rng().lower(),d.rng().upper()
    lo_t=-(hi.min(ZERO)/2).tanh()
    hi_t=-(lo.min(ZERO)/2).tanh()
    # h''(x) for the correction is cool * t(1-t^2), t in [0,1].
    curv=(cool*lo_t.union(hi_t)*(1-sq(lo_t.union(hi_t)))).intersection(
          ZERO.union(2*cool/(3*R(3).sqrt())))
    def m(a,b):return (1-f)*a+f*b
    return Tm(val,m(i.z,c.z),m(i.t,c.t),m(i.r,c.r)+curv*sq(d.dev())/2)

def acceleration(v,x,z,T,lead):
    X,y,vl,al=lead
    g=X-x
    assert g.rng()>0 and v.rng()>0
    if y==0:s=g
    else:
        p=g+(z.square()*(y*y)-W*W/4)/g
        s=(p+(p.square()+W*W).sqrt())/2
    dv=v-vl
    idm=(1-(v/v0).square().square()-((2+v*(T+dv/coef))/s).square())*accel
    a=al.min(accel)
    if a==0:cah=-dv.relu2()/(s*2)
    elif a<0:
        switch=dv*vl+s*(2*a)
        if switch.rng()>0:cah=a-dv.square()/(s*2)
        else:
            den=vl*vl-s*(2*a)
            cah=(v.square()*a-switch.relu2()/(s*2))/den
    else:
        assert (dv*vl+s*(2*a)).rng()>0
        cah=a-dv.relu2()/(s*2)
    return model_mix(idm,cah)

def move(cur,z,T,leads,tight):
    x,v=cur
    vv,xx=(v.linear(),x.linear()) if tight else (v,x)
    a,b=[acceleration(vv,xx,z,T,l) for l in leads]
    nxt=vv+a.minimum(b)*dt
    if tight:
        # Propagate state error through the Jacobian only. The remainder in
        # nxt encloses the map evaluated on the common linear part.
        V=vv.rng()+v.r.union(ZERO)
        X=xx.rng()+x.r.union(ZERO)
        d=[actor(V,X,(z.rng(),T.rng()),l,True) for l in leads]
        rem=[]
        for k,(val,av,ax,_,_) in enumerate(d):
            if val>d[1-k][0]:continue
            rem.append((1+dt*av)*v.r+dt*ax*x.r)
        nxt.r+=rem[0].union(rem[-1])
    return (x+(v+nxt)*(dt/2),nxt)

def cell(sc,z,T,slopes,tight):
    cur=(Tm(ZERO),Tm(R(16)))
    obs=[];score=Tm(ZERO)
    for i in range(40):
        cur=move(cur,z,T,sc[0][i],tight)
        if (i+1)%10==0:
            obs.append(pair(cur[1].rng()))
            score+=cur[1]*(R(len(obs))/10)
    ends=[]
    for press in [0,1]:
        branch=cur
        for i in range(40,80):branch=move(branch,z,T,sc[press][i],tight)
        ends.append(branch[0])
    q=ends[0]-ends[1]
    strips=[pair((q-score*k).rng()) for k in slopes]
    return dict(z=pair(z.rng()),T=pair(T.rng()),mu=obs,q=pair(q.rng()),score=pair(score.rng()),
                residual=strips,tm=[[pair(x) for x in (m.c,m.z,m.t,m.r)] for m in [score,q]])

def model(nz,nt,slopes,g=65,vl=16,tight=True):
    sc=[[schedule(p,i,R(str(g)),R(str(vl))) for i in range(80)] for p in [0,1]]
    rows=[]
    for i in range(nz):
        for j in range(nt):
            z=Tm(3+R(4*i+2)/nz,R(2)/nz)
            T=Tm(R('1.3')+R(2*j+1)/(10*nt),ZERO,R(1)/(10*nt))
            rows.append(cell(sc,z,T,slopes,tight))
    return rows
