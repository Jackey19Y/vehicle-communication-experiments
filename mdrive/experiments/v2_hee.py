"""HEE video 2, Geiger & Straehle 2021, CC BY-SA 4.0. See DATA.md."""
import csv
from math import sqrt
from statistics import mean, stdev, correlation
from src.v2 import simulate, K, score, save


def run():
    with open("results/hee_short.csv") as f:
        data = {(int(r["object"]),int(r["frame"])):
                (float(r["s_m"]),float(r["edge_proxy_m"]),float(r["speed_source"])/3.6)
                for r in csv.DictReader(f)}
    assert len(data)==303
    speeds = [data[56,t][2] for t in range(1506,1607)]
    slope = sum((i-50)*v for i,v in enumerate(speeds))/sum(i*i for i in range(-50,51))
    res = [v-mean(speeds)-slope*(i-50) for i,v in enumerate(speeds)]
    rho = mean(correlation(res[:-k],res[k:]) for k in (12,13))
    sd = stdev(res)
    w = (1/6,2/6,3/6)
    s = sd*sqrt(sum(a*b*rho**abs(i-j) for i,a in enumerate(w) for j,b in enumerate(w)))
    measured, models = [], []
    for frame in (1506,1531,1556):
        x,y,v = data[56,frame]
        e,d,ve = data[54,frame]
        l,_,vl = data[50,frame]
        measured.append(dict(frame=frame, prior_s=(frame-1506)/25,
                             center_offsets=[e-x,l-x],speed_B_E_L=[v,ve,vl],lateral=abs(d-y)))
        # Approximate equal 4.5 m car lengths. Freeze measured lateral offset
        # at start, then impose the synthetic smooth probe and commit branch.
        init = (e-x-4.5,l-x-4.5,v,ve,vl,abs(d-y))
        # End speed is zero. The smooth path's minimum slack is within
        # 0.02 m of its endpoint slack (see the matched controls check).
        from src.v2 import controls
        slack = controls("smooth")["slack_lower_m"]+init[-1]-3.6
        if slack <= 0:
            models.append(dict(frame=frame, feasible=False, end_y=init[-1]-.5))
            continue
        vals = []
        for i in range(41):
            for j in range(5):
                m,g,_,_ = simulate((3+i/10,1.3+.05*j),"smooth",init)
                vals.append((score(m),g))
        # One-sided inversion over a discrete driver library only.
        width = max(g-f for u,g in vals for z,f in vals if z>=u-K*s)
        models.append(dict(frame=frame,feasible=True,grid_upper_m=width, G_range_m=[min(g for _,g in vals),
                           max(g for _,g in vals)],end_y=init[-1]-.5))
    result = dict(measured=measured, residual_sd=sd,rho_approx_half_s=rho,
                  assumed_score_sd=s, model_only=models, counterfactual_labels=False)
    print(result)
    save("hee",result)


if __name__=="__main__":
    run()
