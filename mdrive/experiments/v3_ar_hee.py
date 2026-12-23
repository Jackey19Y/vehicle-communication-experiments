"""Stationary AR(1), then HEE video 2 (CC BY-SA 4.0, see DATA.md)."""
import math
from src.v3 import kernel, grid, save, load, PATHS, certify
from src.v3_pairs import search, menu_points, KEYS


def noise(rho,sigma):
    return sigma*math.sqrt((14+16*rho+6*rho*rho)/36)


def run():
    old=load_hee()
    result={}
    with kernel() as lib:
        boxes=grid(lib,paths=5)
        data=menu_points(lib)
        for rho in (0.,.4689,.7):
            sd=noise(rho,.1)
            lower=search(*data,rho=rho,mix=False)
            upper={}
            for i,p in enumerate(PATHS):
                upper[p]={}
                for label,ref in (("act",boxes[i]),("ref",boxes[0])):
                    v=certify(boxes[i],ref,sd)
                    upper[p].update({label+"_"+k:v[k] for k in ("all","gate")})
            best={k:min(r[k] for r in upper.values()) for k in KEYS}
            assert all(lower[k]["det"]<=best[k] for k in KEYS)
            result[str(rho)]=dict(sd=sd,lower=lower,upper=upper)
            print(rho,sd,[(k,lower[k]["det"],lower[k]["static"][0],best[k]) for k in KEYS])
        sd=noise(old["rho_approx_half_s"],old["residual_sd"])
        inferred=[]
        for r,prior in zip(old["measured"],old["model_only"]):
            if not prior["feasible"]: continue
            init=[g-4.5 for g in r["center_offsets"]]+r["speed_B_E_L"]+[r["lateral"]]
            g=grid(lib,init=init)[0]
            inferred.append(dict(frame=r["frame"],init=init,sd=sd,width=certify(g,sd=sd)["all"],
                                 G_range=[min(b[2] for b in g),max(b[3] for b in g)]))
        print(inferred)
    save("ar_hee",dict(ar=result,measured=old["measured"],rho_proxy=old["rho_approx_half_s"],
                       sd_proxy=old["residual_sd"],model_only=inferred,
                       counterfactual_labels=False))


def load_hee():
    import json
    from pathlib import Path
    return json.loads(Path("results/v2_hee.json").read_text())


if __name__=="__main__":
    run()
