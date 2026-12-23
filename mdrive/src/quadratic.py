"""Small second-order Taylor model for the *same* two driver parameters.

A jet is c + z*u + t*v + a*u² + b*u*v + d*v² + r with |u|,|v|<=1.
Coefficients and the analytic remainder r are Arb balls. See appendix.
"""
from src.box import R,ZERO,dt,accel,cool,v0,coef,W,pair
from src.gradient import schedule,actor
ONE=R(1)
UNIT=(-ONE).union(ONE)
POS=ZERO.union(ONE)
def sq(p):
    return (p.abs_lower()**2).union(p.abs_upper()**2)
class Quad:
    __slots__=('c','z','t','a','b','d','r')
    def __init__(self,c,z=ZERO,t=ZERO,a=ZERO,b=ZERO,d=ZERO,r=ZERO):
        self.c,self.z,self.t,self.a,self.b,self.d,self.r=c,z,t,a,b,d,r
    def lin(self):
        return UNIT*(abs(self.z)+abs(self.t))
    def quad(self):
        return POS*self.a+UNIT*self.b+POS*self.d
    def dev(self):return self.lin()+self.quad()+self.r
    def rng(self):return self.c+self.dev()
    def poly(self):return Quad(self.c,self.z,self.t,self.a,self.b,self.d)
    def __add__(s,o):
        if isinstance(o,Quad):return Quad(s.c+o.c,s.z+o.z,s.t+o.t,s.a+o.a,s.b+o.b,s.d+o.d,s.r+o.r)
        return Quad(s.c+o,s.z,s.t,s.a,s.b,s.d,s.r)
    __radd__=__add__
    def __neg__(s):return Quad(-s.c,-s.z,-s.t,-s.a,-s.b,-s.d,-s.r)
    def __sub__(s,o):
        if isinstance(o,Quad):return Quad(s.c-o.c,s.z-o.z,s.t-o.t,s.a-o.a,s.b-o.b,s.d-o.d,s.r-o.r)
        return Quad(s.c-o,s.z,s.t,s.a,s.b,s.d,s.r)
    def __rsub__(s,o):return (-s)+o
    def __mul__(s,o):
        if not isinstance(o,Quad):return Quad(s.c*o,s.z*o,s.t*o,s.a*o,s.b*o,s.d*o,s.r*o)
        sl,ol=s.lin(),o.lin()
        sq0,oq=s.quad()+s.r,o.quad()+o.r
        return Quad(s.c*o.c,s.c*o.z+s.z*o.c,s.c*o.t+s.t*o.c,
                    s.c*o.a+s.a*o.c+s.z*o.z,
                    s.c*o.b+s.b*o.c+s.z*o.t+s.t*o.z,
                    s.c*o.d+s.d*o.c+s.t*o.t,
                    s.c*o.r+s.r*o.c+sl*oq+sq0*(ol+oq))
    __rmul__=__mul__
    def chain(s,y,dy,d2y,rem=ZERO):
        h=s.quad()+s.r
        return Quad(y,dy*s.z,dy*s.t,dy*s.a+d2y*s.z*s.z,dy*s.b+2*d2y*s.z*s.t,dy*s.d+d2y*s.t*s.t,
                    dy*s.r+d2y*h*(2*s.lin()+h)+rem)
    def rec(s):
        h=s.dev()
        assert s.c+h>0
        a=ONE/s.c;b=a*a
        return s.chain(a,-b,a*b,-h*sq(h)*a*b/(s.c+h))
    def __truediv__(s,o):
        return s*(o.rec() if isinstance(o,Quad) else ONE/o)
    def __rtruediv__(s,o):return s.rec()*o
    def sqrt(s):
        a=s.c.sqrt();h=s.dev()
        assert s.c+h>0
        # f'''(x)/6 = 1/(16*x^(5/2)).
        r=(s.c+h.union(ZERO))
        return s.chain(a,ONE/(2*a),-ONE/(8*s.c*a),h*sq(h)/(16*r*r*r.sqrt()))
    def square(s):return s.chain(s.c*s.c,2*s.c,ONE)
    def relu2(s):
        q=s.rng()
        if q<=0:return Quad(ZERO)
        if q>=0:return s.square()
        if s.c>=0:
            a=s.square()
            a.r-=sq(q.min(ZERO))
            return a
        return Quad(ZERO,r=sq(q.max(ZERO)))
    def minimum(s,t):
        if t.c<s.c:s,t=t,s
        a=t.poly()-s.poly()
        return Quad(s.c,s.z,s.t,s.a,s.b,s.d,s.r.min(a.rng()+t.r))
def model_mix(i,c):
    d=i-c
    h=(d.c.min(ZERO)/2).tanh()
    val=i.c+cool*(2*h-d.c.min(ZERO))
    f=cool*h*h
    e=d.dev()
    # Correction has Lipschitz second derivative bounded by cool/2.
    err=ZERO if d.c>=0 and d.c+e>=0 else UNIT*(cool/12)*abs(e)**3
    g=-cool*h*(1-h*h)/2
    def m(a,b):return (1-f)*a+f*b
    high=d.quad()+d.r
    return Quad(val,m(i.z,c.z),m(i.t,c.t),m(i.a,c.a)+g*d.z*d.z,
                m(i.b,c.b)+2*g*d.z*d.t,m(i.d,c.d)+g*d.t*d.t,
                m(i.r,c.r)+g*high*(2*d.lin()+high)+err)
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
    vv,xx=(v.poly(),x.poly()) if tight else (v,x)
    a,b=[acceleration(vv,xx,z,T,l) for l in leads]
    nxt=vv+a.minimum(b)*dt
    if tight:
        # Propagate state error through the Jacobian only. The remainder in
        # nxt encloses the map evaluated on the common quadratic part.
        V=vv.rng()+v.r.union(ZERO)
        X=xx.rng()+x.r.union(ZERO)
        # The lateral input may itself be a quadratic model when the
        # two free parameters are the continuous prefix controls.
        def interval_lead(lead):
            x0,y0,v0,a0=lead
            return x0,(y0.rng() if isinstance(y0,Quad) else y0),v0,a0
        d=[actor(V,X,(z.rng(),T.rng()),interval_lead(l),True) for l in leads]
        rem=[]
        for k,(val,av,ax,_,_) in enumerate(d):
            if val>d[1-k][0]:continue
            rem.append((1+dt*av)*v.r+dt*ax*x.r)
        nxt.r+=rem[0].union(rem[-1])
    return (x+(v+nxt)*(dt/2),nxt)

def cell(sc,z,T,slopes,tight):
    cur=(Quad(ZERO),Quad(R(16)))
    obs=[];score=Quad(ZERO)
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
                residual=strips,tm=[[pair(x) for x in (m.c,m.z,m.t,m.a,m.b,m.d,m.r)] for m in [score,q]])

def model(nz,nt,slopes,g=65,vl=16,tight=True):
    sc=[[schedule(p,i,R(str(g)),R(str(vl))) for i in range(80)] for p in [0,1]]
    rows=[]
    for i in range(nz):
        for j in range(nt):
            z=Quad(3+R(4*i+2)/nz,R(2)/nz)
            T=Quad(R('1.3')+R(2*j+1)/(10*nt),ZERO,R(1)/(10*nt))
            rows.append(cell(sc,z,T,slopes,tight))
    return rows
