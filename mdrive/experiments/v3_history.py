"""Pre-contact observations vs an oracle revealing the time headway."""
from math import dist, hypot
from src.v3 import (kernel, grid, points, row, candidates, output, matrix, unpack,
                    certify, REQ, save, obs)


def history(lib,side,boxes):
    p=output(len(boxes)*8)
    lib.past(len(boxes),matrix(boxes),side,p)
    return unpack(p,8)


def weights(lib,side):
    # Minimum norm solution J' w = grad G at the single nominal point.
    h=.0001
    d=[(3.85+h,1.4),(3.85-h,1.4),(3.85,1.4+h),(3.85,1.4-h)]
    r=points(lib,[row(0,x) for x in d])
    past=history(lib,side,[(z,z,t,t) for z,t in d])
    v=[obs([0]*4+p)+obs(a)+[(a[2]+a[3])/2] for p,a in zip(past,r)]
    (x,y)=[[a-b for a,b in zip(v[j],v[j+1])] for j in (0,2)]
    g,k=x.pop(),y.pop()
    def dot(a,b): return sum(u*v for u,v in zip(a,b))
    s,t,u=dot(x,x),dot(y,y),dot(x,y)
    w=[(t*g-u*k)*a+(s*k-u*g)*b for a,b in zip(x,y)]
    return [a/hypot(*w) for a in w]


def lower(drivers,rows,known=False):
    best={"all":[0.],"gate":[0.]}
    m=list(map(obs,rows))
    for i,(z,t) in enumerate(drivers):
        for j,(zz,tt) in enumerate(drivers):
            if known and t!=tt:continue
            gap=rows[j][2]-rows[i][3]-1e-8
            gate=rows[j][2]-REQ-1e-8 if rows[i][3]<REQ-1e-8 else 0.
            if gap<=best["all"][0] and gate<=best["gate"][0]: continue
            D=10*dist(m[i],m[j])+1e-6
            if D<2.92640:
                for key,v in zip(("all","gate"),(gap,gate)):
                    if v>best[key][0]: best[key]=[v,drivers[i],drivers[j],D]
    return best


def run():
    with kernel("src/v3_past.cpp") as lib:
        nz,nt=240,40
        g=grid(lib,nz,nt)[0]
        drivers=candidates()
        pts=points(lib,[row(0,x) for x in drivers])
        out={"online":dict(lower=lower(drivers,pts),upper=certify(g))}
        slices=[certify(g[j::nt]) for j in range(nt)]
        out["known_T"]=dict(lower=lower(drivers,pts,True),
                            upper={k:max(s[k] for s in slices) for k in ("all","gate")})
        boxes=[(3+4*i/nz,3+4*(i+1)/nz,1.3+.2*j/nt,1.3+.2*(j+1)/nt)
               for i in range(nz) for j in range(nt)]
        for side in (36,54):
            w=weights(lib,side)
            vals=history(lib,side,boxes)
            rows=[]
            for a,b in zip(vals,g):
                limits=a+b[4:]
                terms=[(min(x*l,x*h),max(x*l,x*h))
                       for x,l,h in zip(w,limits[::2],limits[1::2])]
                rows.append([sum(l for l,h in terms)-1e-9,sum(h for l,h in terms)+1e-9,*b[2:4]])
            extra=history(lib,side,[(z,z,t,t) for z,t in drivers])
            assert max(h-l for r in extra for l,h in zip(r[::2],r[1::2]))<1e-8
            out[str(side)]=dict(lower=lower(drivers,[r+p for r,p in zip(pts,extra)]),
                                upper=certify(rows,sd=.100000001),weights=w)
    for k,v in out.items():
        print(k,v)
        assert all(v["lower"][a][0]<=v["upper"][a] for a in ("all","gate"))
    save("history",out)


if __name__=="__main__":
    run()
