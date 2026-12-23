"""Coupled decisions under shared measurement noise, matched first second."""
import json
from pathlib import Path
from src.v2 import simulate, save, REQ
from experiments.v2_merge import branches


def run():
    paths = json.loads(Path("results/v2_merge.json").read_text())["paths"]
    out = {}
    for target in ("reference","actual"):
        change = {path:[0.,0.,0.] for path in ("small","large")}
        for i in range(41):
            for j in range(9):
                theta = 3+i/10, 1.3+j/40
                mu, g, _, _ = simulate(theta, "small")
                nu, f, _, _ = simulate(theta, "large")
                if target=="reference":
                    g=f=simulate(theta,"smooth")[1]
                assert mu[0]==nu[0]
                a = branches(mu,paths["small"][target]["score_cut"])
                b = branches(nu,paths["large"][target]["score_cut"])
                # Same score noise: approval events nested on each selected arm.
                for name,delta,truth in [("small",b[1]-a[1],f),("large",a[0]-b[0],g)]:
                    row = change[name]
                    row[0] += max(0.,delta)/369
                    row[1] += max(0.,-delta)/369
                    row[2] += max(0.,delta)*(truth<REQ)/369
        out[target]={}
        for name,(gain,loss,bad) in change.items():
            if target=="actual":
                net = paths["adaptive"]["approval"]-paths[name]["approval"]
                assert abs(gain-loss-net)<2e-5
            out[target][name] = dict(reject_to_approve=gain,approve_to_reject=loss,
                                    new_unsafe_approvals=bad)
    print(out)
    save("flip",out)


if __name__=="__main__":
    run()
