"""V3 menu: continuous-driver upper bounds vs fixed witnesses."""
from src.v3 import PATHS, N, REQ, SD, kernel, grid, points, row, obs, certify, save
from src.v3_pairs import menu_points, search, KEYS
from experiments.v2_merge import branches, risk


def run():
    with kernel() as lib:
        boxes=grid(lib,paths=5)
        data=menu_points(lib)
        priors=[points(lib,[row(k,(3+i/10,1.3+j/40)) for i in range(41) for j in range(9)])
                for k in range(5)]
    lower=search(*data)
    upper={}
    for k,p in enumerate(PATHS):
        upper[p]={}
        for label,t in [("ref",boxes[0]),("act",boxes[k])]:
            r=certify(boxes[k],t)
            upper[p].update({label+"_"+a:b for a,b in r.items()})
    upper["adaptive"]={k:max(upper[p][k] for p in PATHS[3:]) for k in KEYS}
    risks={}
    for k,p in enumerate((*PATHS,"adaptive")):
        probs,bad,shifts=[],[],[]
        for rows in zip(*priors):
            prob=err=shift=0.
            for j in ([k] if k<5 else [3,4]):
                m=obs(rows[j])
                cut=upper[PATHS[j]]["act_cut"]
                g=rows[j][2]
                if k<5:
                    u=N.cdf((rows[j][0]-cut)/SD)
                    mass=1.
                else:
                    u=branches(m,cut)[j-3]
                    mass=N.cdf((16.25-m[0])*10*(1 if j==3 else -1))
                prob+=u
                err+=u*(g<REQ)
                shift+=mass*(g-rows[0][2])
            probs.append(prob);bad.append(err);shifts.append(shift)
        risks[p]=dict(risk(probs,bad),shift=sum(shifts)/len(shifts))
        assert risks[p]["worst_false"]<=.05
    for key in KEYS:
        v=lower[key]
        best=min(upper[p][key] for p in PATHS)
        assert v["static"][0]<=v["det"]+1e-7 and v["det"]<=best
        print(key,[round(x[0],5) for x in v["by_first"]],v["static"][0],
              (v["mixture"] or {}).get("lower"),best,upper["smooth"][key])
    print("LP",lower["path_lp"])
    save("sandwich",dict(lower=lower,upper=upper,risks=risks))


if __name__=="__main__":
    run()
