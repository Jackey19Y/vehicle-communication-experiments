"""Same 2 s online window, additional pre-window speeds vs. known headway."""
from itertools import combinations
from math import dist
from src.v2 import simulate, K, save
from src.mridm import accel, effective_gap


def past(theta):
    # Invert the discrete map, keeping the initial state of the online
    # experiment identical. Both lead vehicles travel at 16 m/s.
    z, T = theta
    x, v = 0., 16.
    readings = []
    for i in range(1,41):
        u = v
        for _ in range(15):
            p = x-(u+v)/40
            e = effective_gap(12-.8*i-p,3.6,z)
            a = min(accel(e,u,16,T=T), accel(65-.8*i-p,u,16,T=T))
            un = v-a/20
            if abs(un-u) < 1e-11:
                break
            u = un
        assert abs(u+a/20-v)<1e-10 and u>0
        x,v = p,u
        if i%10==0:
            readings.append(v)
    return readings[::-1]


def run():
    grid = [(3+i/20,t) for i in range(81) for t in (1.3,1.4,1.5)]
    rows = {d:(*simulate(d,"smooth")[:2],past(d)) for d in grid}
    result = {}
    for mode in ["online","extra_2s","known_T"]:
        best = 0.
        for x,y in combinations(grid,2):
            if mode=="known_T" and x[1]!=y[1]:
                continue
            m,g,h = rows[x]
            n,f,k = rows[y]
            D = 10*dist(h+m,k+n) if mode=="extra_2s" else 10*dist(m,n)
            if D<K-1e-6 and abs(g-f)>best:
                best=abs(g-f)
                result[mode]=dict(lower_m=best-1e-8,D=D,drivers=[x,y])
    assert result["extra_2s"]["lower_m"]<=result["online"]["lower_m"]
    save("history",result)
    print(result)


if __name__=="__main__":
    run()
