"""Use the same polynomial enclosure for TWO continuous timing controls.
The driver pair is fixed. The control parameters may be history-dependent.
"""
from src.quadratic import Quad,move
from src.box import R,dt,ZERO
from src.gradient import schedule

def act(theta,mid=(0,0),half=(.08,.08),g=65,vl=16):
    center=[R(str(x)) for x in mid]
    h=[R(str(x)) for x in half]
    controls=[Quad(center[0],h[0]),Quad(center[1],ZERO,h[1])]
    z,T=map(lambda s:Quad(R(s)),theta)
    cur=Quad(ZERO),Quad(R(16))
    obs=[]
    for i in range(40):
        e,l=schedule(False,i,R(str(g)),R(str(vl)))
        u=i*dt-i//20
        X,y,ve,a=e
        y=y-controls[i//20]*(R('.35')*16*u*u*(1-u)**2)
        cur=move(cur,z,T,((X,y,ve,a),l),True)
        if (i+1)%10==0:obs.append(cur[1])
    def end(p):
        c=cur
        for i in range(40,80):
            c=move(c,z,T,schedule(p,i,R(str(g)),R(str(vl))),True)
        return c[0]
    return obs,end(0)-end(1)

def distance_upper(x,y):
    ds=sum((10*(a-b)).square() for a,b in zip(x,y))
    return ds.rng().upper().sqrt().upper()
