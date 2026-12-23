"""Finite witnesses in a continuous driver box, chosen before any observations."""
from itertools import combinations
from math import hypot, log, sqrt
from src.v3 import GROUPS, REQ, N, candidates, points, row, obs

KEYS=("ref_all","act_all","ref_gate","act_gate")


def menu_points(lib):
    drivers=candidates()
    rows=points(lib,[row(k,d) for d in drivers for k in range(5)])
    return drivers,[rows[i:i+5] for i in range(0,len(rows),5)]


def hockey(d,lam):
    if d<=1e-9:
        return max(0.,1-lam)
    u=log(lam)/d
    return N.cdf(d/2-u)-lam*N.cdf(-d/2-u)


def mixture(pool):
    # A fixed equal-weight pair of components. Optimize the common dual slope.
    best=None
    ordered=sorted(pool,reverse=True)
    for j,b in enumerate(ordered):
        if best and b[0]<=best["lower"]:
            break
        for a in ordered[:j]:
            if max((d+e)/2 for d,e in zip(a[3],b[3]))>3.4:
                continue
            def power(l):
                return .05*l+max((hockey(x,l)+hockey(y,l))/2 for x,y in zip(a[3],b[3]))
            lo,hi=.1,5.
            for _ in range(21):
                u=(2*lo+hi)/3
                v=(lo+2*hi)/3
                if power(u)<power(v): hi=v
                else: lo=u
            lam=(lo+hi)/2
            if power(lam)<.899999:
                best=dict(lower=b[0],power=power(lam)+1e-7,lam=lam,pairs=[a,b])
                break
    return best


def search(drivers,rows,rho=0.,mix=True):
    # Order by reference G. Every retained witness is also checked on its own paths.
    order=sorted(range(len(rows)),key=lambda i:rows[i][0][2])
    speed=[[obs(r) for r in paths] for paths in rows]
    q=sqrt(1-rho*rho)
    def D(x,y):
        a,b,c=x[0]-y[0],x[1]-y[1],x[2]-y[2]
        return 10*hypot(a,(b-rho*a)/q,(c-rho*b)/q)+1e-7
    best={key:[(0,)]*5 for key in KEYS}
    pools={key:[] for key in KEYS}
    masks={}
    for ii,i in enumerate(order):
        l=rows[i]
        for j in order[ii+1:]:
            h=rows[j]
            ref=h[0][2]-l[0][3]-1e-8
            near=l[0][3]<REQ+.6 and h[0][2]>REQ-.6
            if ref<.7 and not near: continue
            if D(speed[i][0],speed[j][0])>5.: continue
            ds=[D(x,y) for x,y in zip(speed[i],speed[j])]
            if min(ds)>3.6: continue
            costs=ds[:3]+[max(ds[3:])]
            gaps=[y[2]-x[3]-1e-8 for x,y in zip(l,h)]
            gate=[y[2]-REQ-1e-8 if x[3]<REQ-1e-8 else -1 for x,y in zip(l,h)]
            for key,values in zip(KEYS,([ref]*5,gaps,[gate[0]]*5,gate)):
                winners=best[key]
                for k,arm in enumerate((*GROUPS,range(5))):
                    d=costs[k] if k<4 else max(costs)
                    if d<2.92640:
                        w=min(values[a] for a in arm)
                        if w>winners[k][0]: winners[k]=(w,drivers[i],drivers[j],d)
                w=min(values)
                if mix and w>0 and max(costs)<3.5:
                    pools[key].append((w,drivers[i],drivers[j],costs))
            if mix and max(gate)>0:
                for w in set(gate):
                    if w<=0: continue
                    mask=sum(1<<k for k,a in enumerate(GROUPS) if min(gate[m] for m in a)>=w)
                    if not mask: continue
                    d=max(costs[k] for k in range(4) if mask>>k&1)
                    if d<2.92640:
                        masks.setdefault(mask,[]).append((w,d,drivers[i],drivers[j]))
    result={}
    for key,b in best.items():
        assert all(len(item)==4 for item in b), (key,b)
        result[key]=dict(by_first=b[:4],det=min(x[0] for x in b[:4]),static=b[4])
        if mix:
            # Include the best static witness alongside the most promising candidates.
            pool=sorted(pools[key],reverse=True)
            shortlist=pool[:16]+[x for x in pool if max(x[3])<2.92640][:3]
            shortlist=list({(x[1],x[2]):x for x in shortlist}.values())
            result[key]["mixture"]=mixture(shortlist)
    if mix:
        result["path_lp"]=path_lp(masks)
    return result


def path_lp(masks):
    # If paths in S are all unsafe vs adequate, then p(S)*(1-E_lam)
    # <= beta+lambda*alpha. Maximize the total allowed mass on four arms.
    # Each disjoint partition gives a feasible dual cover, sufficient for rejection.
    def partitions(mask):
        if not mask:
            yield []
        for a in masks:
            if a & mask==a and a & (mask & -mask):
                for rest in partitions(mask^a): yield [a]+rest
    parts=list(partitions(15))
    def capacity(d):
        return min((.1+.05*l)/max(1e-12,1-hockey(d,l)) for l in (.5,1,1.5,2,2.5,3,4))
    lo,hi=0.,2.
    proof=None
    for _ in range(16):
        w=(lo+hi)/2
        limits={}
        for m,choices in masks.items():
            v=min((x for x in choices if x[0]>=w),key=lambda x:x[1],default=None)
            if v: limits[m]=(capacity(v[1]),v)
        valid=[p for p in parts if all(a in limits for a in p)]
        value,p=min(((sum(limits[a][0] for a in p),p) for p in valid),default=(2,[]))
        if value<.999999:
            proof=dict(lower=w,mass=value,dual={a:limits[a] for a in p})
            lo=w
        else: hi=w
    return proof
