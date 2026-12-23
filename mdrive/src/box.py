"""Small interval check with python-flint/Arb. Encloses the discrete longitudinal
recursion only. All setup numbers are read as exact decimal inputs. No attempt
to certify an unmodelled vehicle, continuity of nature, or a real-world action.
"""
from flint import arb as R,ctx
from math import nextafter,inf
ctx.prec=86
ZERO=R(0); dt=R(1)/20; accel=R(3)/2; coef=2*R(3).sqrt()
cool=R(99)/100; W=R(19)/10; v0=R(31)

def pair(x):
    return (nextafter(float(x.lower()),-inf),nextafter(float(x.upper()),inf))

def distance(g,lateral,z):
    # Eq. 12 in stable angle form: t=2*(W/2)*cot(theta).
    # The map t->(t+sqrt(t*t+W*W))/2 is increasing.
    if lateral==0:return g
    d=lateral*z
    rem=d*d-W*W/4
    assert g>0 and rem>0
    # g + rem/g is convex in g; bound by tangent derivative enclosure.
    mid=g.mid()
    alt=mid+rem/mid+(g-mid)*(1-rem/(g*g))
    a=(g+rem/g).intersection(alt)
    return (a+(a*a+W*W).sqrt())/2

def mix(idm,cah):
    # Nondecreasing in both arguments. Take endpoints separately to
    # preserve correlation in the tanh transition.
    def f(x,y):
        r=(x-y).min(ZERO)
        return x+cool*(2*(r/2).tanh()-r)
    return f(idm.lower(),cah.lower()).union(f(idm.upper(),cah.upper()))

def advance_speed(v,g,vl,al,T):
    # Bound F(v)=v+dt*accel(v) using monotonicity in the CURRENT speed only.
    # For activated rational CAH, denominator >= vl*v > 0.
    desire=2+v*T+v*(v-vl)/coef
    d_desire=T+(2*v-vl)/coef
    d_idm=accel*(4*v**3/v0**4+2*abs(desire*d_desire)/(g*g))
    a=al.min(accel)
    d_cah=(2*abs(a)/vl).max(abs(v-vl)/g)
    if not (v>0 and vl>0 and g>0 and dt*d_idm<1 and dt*d_cah<1):
        raise ValueError("interval too wide to prove monotonicity")
    def f(x):
        sstar=2+x*T+x*(x-vl)/coef
        idm=accel*(1-(x/v0)**4-(sstar/g)**2)
        switching=vl*(x-vl)+2*g*a
        def rational():
            den=vl*vl-2*g*a
            if not den>0:raise ValueError("CAH denominator")
            return x*x*a/den
        def piece():
            return a-(x-vl).max(ZERO)**2/(2*g)
        cah=rational() if switching<=0 else piece() if switching>0 else rational().union(piece())
        return x+dt*mix(idm,cah)
    return f(v.lower()).union(f(v.upper()))

def motion(g0,vl0,z,T,press,initial=None):
    # Hold the pre-query script fixed. The two arms branch at 2 s.
    if initial is None:
        current=(ZERO,R(16),[])
    else:
        current=initial
    x,v,obs=current
    for i in (range(40) if initial is None else range(40,80)):
        t=dt*i;past=(t-2).max(ZERO)
        if i<40:
            m=i//20;u=t-m
            y=R('3.6')-R('.35')*(m+u*u*(3-2*u))
            ae=al=ZERO
        else:
            u=(t-2)/2
            y=R('2.9')-(R('1.1')*u*u*(3-2*u) if press else 0)
            ae=R('-1.3');al=R('1.6')
        ge=12+16*t+ae*past*past/2-x
        gl=g0+vl0*t+al*past*past/2-x
        ve=16+ae*past
        vl=vl0+al*past
        e=advance_speed(v,distance(ge,y,z),ve,ae,T)
        l=advance_speed(v,gl,vl,al,T)
        vn=e.min(l)
        x=x+dt*(v+vn)/2
        v=vn
        if (i+1)%10==0 and i<40:obs.append(v)
    return x,v,obs

def cell(g0,vl0,z,T):
    p=motion(g0,vl0,z,T,False)
    held=motion(g0,vl0,z,T,False,p)[0]
    move=motion(g0,vl0,z,T,True,p)[0]
    return p[2],held-move

def cells(g=65,vl=16,nz=8,nt=2):
    rows=[]
    for i in range(nz):
        for j in range(nt):
            z=(3+R(4)*i/nz).union(3+R(4)*(i+1)/nz)
            T=(R('1.3')+R(j)/(5*nt)).union(R('1.3')+R(j+1)/(5*nt))
            m,q=cell(R(str(g)),R(str(vl)),z,T)
            rows.append(dict(z=pair(z),T=pair(T),mu=[pair(a) for a in m],q=pair(q)))
    return rows
