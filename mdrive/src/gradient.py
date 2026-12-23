"""Centered interval extension for the dependence on two persistent driver
parameters. The two post-fork paths have exactly the same parameter box.
Time grid and longitudinal dynamics match experiments/sanity.py.
"""
from src.box import R, ZERO,dt,coef,accel,cool,W,v0,mix,distance,pair

ONE=R(1)
def schedule(press,i,g0,vl0):
    t=dt*i
    if i<40:
        m=i//20;u=t-m
        y=R('3.6')-R('.35')*(m+u*u*(3-2*u))
        ae=al=past=ZERO
    else:
        u=(t-2)/2
        y=R('2.9')-(R('1.1')*u*u*(3-2*u) if press else 0)
        ae=R('-1.3');al=R('1.6');past=t-2
    return (12+16*t+ae*past*past/2,y,16+ae*past,ae),(g0+vl0*t+al*past*past/2,ZERO,vl0+al*past,al)

def actor(v,x,par,leader,grad):
    z,T=par
    X,y,vl,al=leader
    g=X-x
    assert g>0 and v>0 and vl>0
    s=distance(g,y,z)
    assert s>0
    want=2+v*T+v*(v-vl)/coef
    idm=accel*(1-(v/v0)**4-(want/s)**2)
    a=al.min(accel)
    switch=vl*(v-vl)+2*s*a
    use_r=not switch>0
    use_p=not switch<=0
    if use_r:
        den=vl*vl-2*s*a
        assert den>0
        cr=v*v*a/den
    if use_p:
        dv=(v-vl).max(ZERO)
        cp=a-dv*dv/(2*s)
    def choose(c,d):
        if use_r and use_p:return c.union(d)
        return c if use_r else d
    if use_r and use_p and a>0:
        # Positive acceleration can introduce a jump at the switch.
        # Use no derivative enclosure across that surface.
        raise ValueError("positive CAH transition: subdivide or use another bound")
    cah=choose(cr if use_r else None,cp if use_p else None)
    val=mix(idm,cah)
    if not grad: return val
    if y==0:
        sg=ONE;sz=ZERO
    else:
        r=(y*z)**2-W*W/4
        a0=g+r/g
        fac=(1+a0/(a0*a0+W*W).sqrt())/2
        sg=fac*(1-r/(g*g))
        sz=fac*2*y*y*z/g
    vi=-accel*(4*v**3/v0**4+2*want*(T+(2*v-vl)/coef)/(s*s))
    si=2*accel*want*want/(s**3)
    ti=-2*accel*want*v/(s*s)
    vc=choose(2*a*v/den if use_r else None,-dv/s if use_p else None)
    sc=choose(2*a*a*v*v/(den*den) if use_r else None,dv*dv/(2*s*s) if use_p else None)
    h=((idm-cah).min(ZERO)/2).tanh()
    # Blend derivative is a convex combination, weight on CAH is 0.99*tanh^2.
    f=(cool*(h*h)).intersection(ZERO.union(cool))
    def blend(a,b):
        return ((1-f)*a+f*b).intersection(a+f*(b-a)).intersection(a.union(b))
    av=blend(vi,vc);ds=blend(si,sc)
    return val,av,-ds*sg,ds*sz,(1-f)*ti

def next_state(state,box,leaders):
    x,v,gx,gv=state
    dz,dT=box[0]-box[0].mid(),box[1]-box[1].mid()
    # A centered enclosure for the state, using the gradients at every point
    # in this same box. max/min kinks use the hull of active derivatives.
    X=x+gx[0]*dz+gx[1]*dT;V=v+gv[0]*dz+gv[1]*dT
    par=(box[0].mid(),box[1].mid())
    ca=actor(v,x,par,leaders[0],False).min(actor(v,x,par,leaders[1],False))
    vals=[actor(V,X,box,leader,True) for leader in leaders]
    choices=[]
    for i,(a,av,ax,az,at) in enumerate(vals):
        if a>vals[1-i][0]:continue
        choices.append(tuple((1+dt*av)*gv[k]+dt*(ax*gx[k]+ap) for k,ap in enumerate([az,at])))
    out=choices[0] if len(choices)==1 else tuple(a.union(b) for a,b in zip(*choices))
    pose=tuple(a+dt*(b+c)/2 for a,b,c in zip(gx,gv,out))
    vn=v+dt*ca
    return x+dt*(vn+v)/2,vn,pose,out

def tube(z,T,sc,strips=()):
    box=(z,T)
    dz,dT=z-z.mid(),T-T.mid()
    cur=(ZERO,R(16),(ZERO,ZERO),(ZERO,ZERO))
    obs=[];mx=ZERO;md=[ZERO,ZERO]
    def extend(c,g):
        return c+g[0]*dz+g[1]*dT
    for i in range(40):
        cur=next_state(cur,box,sc[0][i])
        if (i+1)%10==0:
            obs.append(extend(cur[1],cur[3]))
            a=R(len(obs))/10
            mx+=a*cur[1]
            md=[j+a*k for j,k in zip(md,cur[3])]
    ends=[]
    for press in [0,1]:
        branch=cur
        for i in range(40,80):branch=next_state(branch,box,sc[press][i])
        ends.append(branch)
    a,b=ends
    diff=[j-k for j,k in zip(a[2],b[2])]
    q=extend(a[0]-b[0],diff)
    strip=[extend(a[0]-b[0]-r*mx,[v-r*m for v,m in zip(diff,md)]) for r in strips]
    return obs,q,extend(mx,md),strip

def centered(g=65,vl=16,nz=8,nt=2,strips=()):
    sc=[[schedule(p,i,R(str(g)),R(str(vl))) for i in range(80)] for p in [0,1]]
    rows=[]
    for i in range(nz):
        for j in range(nt):
            z=(3+R(4)*i/nz).union(3+R(4)*(i+1)/nz)
            T=(R('1.3')+R(j)/(5*nt)).union(R('1.3')+R(j+1)/(5*nt))
            m,q,score,bars=tube(z,T,sc,strips)
            rows.append(dict(z=pair(z),T=pair(T),mu=[pair(a) for a in m],q=pair(q),
                             score=pair(score),residual=[pair(a) for a in bars]))
    return rows
