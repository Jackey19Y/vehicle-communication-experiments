"""Independent scalar replay, fixed witnesses and box inclusion."""
import ctypes as ct
from functools import lru_cache
import math
from random import Random
from src.v3 import (PATHS, GROUPS, kernel, grid, points, row, obs, load, save, REQ,
                    matrix, PTR)
from src.v2 import simulate, smooth
from src.mridm import accel, effective_gap
from src.v3_pairs import KEYS, hockey
from src.v3_abort import retreat
from experiments.v3_continuous import batch


def scalar(z,t,a,b):
    x,v=0.,16.
    mu=[]
    g=100.
    for i in range(81):
        time=i/20
        u=max(time-2,0.)
        ge=12+16*time-.65*u*u-x
        if i>=40:
            g=min(g,ge)
        if i==80:break
        if i<20: y=3.6-a*smooth(time)
        elif i<40:y=3.6-a-(b-a)*smooth(time-1)
        else:y=3.6-b-(1.8-b)*smooth(u/2)
        e=accel(effective_gap(ge,y,z),v,16-1.3*u,-1.3 if i>=40 else 0,T=t)
        l=accel(65+16*time+.8*u*u-x,v,16+1.6*u,1.6 if i>=40 else 0,T=t)
        new=v+min(e,l)/20
        x+=(v+new)/40;v=new
        if i in (9,19,29):mu.append(v)
    return mu,g


def back(theta,side):
    z,t=theta
    x,v=0.,16.
    out=[]
    for i in range(1,41):
        w=v
        for _ in range(25):
            p=x-(v+w)/40
            a=min(accel(effective_gap(12-.8*i-p,side,z),w,16,T=t),
                  accel(65-.8*i-p,w,16,T=t))
            u=v-a/20
            if abs(u-w)<1e-12:break
            w=u
        assert abs(u-w)<1e-10
        x,v=p,u
        if i%10==0:out.append(u)
    return out[::-1]


def inside(r,m,g):
    s=-sum((i+1)*x for i,x in enumerate(m))/6
    for x,l,h in zip([s,g,*m],r[::2],r[1::2]):
        assert l-1e-10<=x<=h+1e-10,(x,l,h)


def run():
    menu=load("sandwich")
    ar=load("ar_hee")
    history=load("history")
    cont=load("continuous")
    turn=load("turn")
    assert turn["wait_true_max"]<.4 and turn["worst_false"]<=.05
    assert cont["retreat"]==retreat()
    rng=Random(312)
    counts={"witness":0,"parameter_boxes":0,"action_boxes":0}
    marginal={}
    with kernel("src/v3_verify.cpp") as lib:
        @lru_cache(None)
        def replay(theta,k):
            m,g,*_=simulate(theta,PATHS[k])
            inside(points(lib,[row(k,theta)])[0],m,g)
            return m,g

        def test(key,x,y,support,w,rho=0.,past=None):
            counts["witness"]+=1
            ds=[]
            for k in support:
                m,l=replay(tuple(x),k)
                n,h=replay(tuple(y),k)
                if key.startswith("ref"):
                    l=replay(tuple(x),0)[1];h=replay(tuple(y),0)[1]
                if key.endswith("gate"):
                    assert l<REQ
                    l=REQ
                assert h-l>=w-1e-9,(key,x,y,h-l,w)
                r=[10*(a-b) for a,b in zip(m,n)]
                extra=[] if not past else [10*(a-b) for a,b in zip(back(x,past),back(y,past))]
                ds.append(math.hypot(*extra,r[0],*((b-rho*a)/math.sqrt(1-rho*rho)
                                                   for a,b in zip(r,r[1:]))))
            return max(ds)

        for rho,obj in [(0.,menu),*((float(k),v) for k,v in ar["ar"].items())]:
            for key in KEYS:
                result=obj["lower"][key]
                for group,(w,x,y,d) in zip((*GROUPS,range(5)),[*result["by_first"],result["static"]]):
                    assert test(key,x,y,group,w,rho)<=d<2.926405
        for label,item in history.items():
            for key,(w,x,y,d) in item["lower"].items():
                side=int(label)/10 if label.isdigit() else None
                if label=="known_T":assert x[1]==y[1]
                assert test(key,x,y,[0],w,past=side)<=d<2.926405
        for mask,(_,pair) in menu["lower"]["path_lp"]["dual"].items():
            w,d,x,y=pair
            active=[k for j,group in enumerate(GROUPS) if int(mask)>>j&1 for k in group]
            assert test("act_gate",x,y,active,w)<=d
        fn=lib.marginal
        fn.argtypes=[PTR,ct.c_double,ct.c_double]
        fn.restype=ct.c_double
        for key in KEYS:
            mix=menu["lower"][key]["mixture"]
            if not mix: continue
            for w,x,y,ds in mix["pairs"]:
                for group,d in zip(GROUPS,ds):
                    assert test(key,x,y,group,w)<=d
            if key.endswith("gate"):
                means=[replay(tuple(z),k)[0] for k in range(5)
                       for _,x,y,_ in mix["pairs"] for z in (x,y)]
                lam=mix["lam"]
                step=.06
                val=fn(matrix(means),lam,step)
                marginal[key]=dict(numerical=val,with_pair=mix["power"],
                    padded=val+2*(1+lam)*step**2+1e-7)

        boxes=grid(lib)[0]
        for j in rng.sample(range(9600),300):
            z=3+4*(j//40+rng.random())/240
            t=1.3+.2*(j%40+rng.random())/40
            inside(boxes[j],*simulate((z,t),"smooth")[:2])
            counts["parameter_boxes"]+=1
        jobs=[]
        for _ in range(220):
            a,b=rng.randrange(8)/16,rng.randrange(8)/16
            jobs.append((a,a+1/16,b,b+1/16,3+rng.random()*4,1.3+rng.random()*.2))
        for (a,c,b,d,z,t),r in zip(jobs,batch(lib,"action_grid",jobs,10)):
            inside(r,*scalar(z,t,rng.uniform(a,c),rng.uniform(b,d)))
            counts["action_boxes"]+=1
        for line in cont["strips"]:
            a,b=line["first"]
            unique={}
            for _,item in [line["all"],line["reference"],*(p for pair in line["gates"] for p in pair)]:
                if item:unique[str(item["pair"])]=item
            jobs=[]
            for item in unique.values():
                x,y=item["pair"]
                for m in range(8):jobs.append((a,b,m/16,(m+1)/16,*x,*y))
                m,g=scalar(*x,(a+b)/2,.25)
                n,h=scalar(*y,(a+b)/2,.25)
                assert math.dist(m,n)*10<=item["D"] and g<=item["lo"] and h>=item["hi"]
                assert replay(tuple(x),0)[1]<=item["reflo"] and replay(tuple(y),0)[1]>=item["refhi"]
                counts["witness"]+=1
            vals=batch(lib,"joint",jobs,4)
            for j,item in enumerate(unique.values()):
                assert item["D"]<2.9264
                for d,g,l,h in vals[8*j:8*j+8]:
                    assert d<=item["D"] and g>=item["gap"] and l<=item["lo"] and h>=item["hi"]
    print(counts,marginal)
    save("check",dict(counts=counts,marginal=marginal,retreat=retreat()))


if __name__=="__main__":
    run()
