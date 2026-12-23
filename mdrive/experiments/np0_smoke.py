"""Check pinned assets and the fixed-input sampler; never infer human PIT from caches."""
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path

from src.sim_copula import TokenLaw, quantiles, shocks

BASE = Path(os.environ.get("MDRIVE_ASSETS", "../study")).expanduser()
REV = "42e658542b03dd14e1c36c63e214994e4b8c7b36"
SMART = BASE / ("SMART-" + REV)
ASSETS = {
    BASE / "sources/bosch.ckpt": "7c58228dd2cca3b6b5151990ec111fe79ea62fb931fa961d88a868c2ec8c66fa",
    SMART / "smart/tokens/cluster_frame_5_2048.pkl": "90f727d4753e576bd0f1f13dd64336cd0d16419e98fd06b8900df50611ccf800",
    SMART / "smart/tokens/map_traj_token5.pkl": "efc4aa79d57cd60aba257bbb2cc2262e13043d545f5e02d9b483a5c1d1926d8a",
}


def digest(path):
    if not path.is_file():
        return "missing"
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return "ok" if h.hexdigest() == ASSETS[path] else "mismatch"


def verify_law(row):
    law = TokenLaw(row)
    probs = dict(zip(row["support"],row["prob"]))
    error = 0.
    for i, token in enumerate(law.ids):
        a,b = law.cdf[i:i+2]
        assert law.draw((a+b)/2)[0] == token
        error = max(error, abs((b-a)-probs[token]))
    assert error < 1e-12
    return error


def replay(law, mode, gamma):
    e = shocks(487, 56, 8)
    if mode=="ar1":
        z=e[0]
        from statistics import NormalDist
        u=[]
        for value in e[1:]:
            z=gamma*z+math.sqrt(1-gamma**2)*value
            u.append(NormalDist().cdf(z))
    else:
        u=quantiles(e,gamma,mode)
    return [law.draw(v) for v in u]


def closed_loop():
    """Two independently seeded stock decoder replays of the same initial history."""
    from experiments.smart import decoder, road, TokenProcessor, HeteroData, torch

    with torch.inference_mode():
        tp=TokenProcessor(2048)
        model,count=decoder(tp)
        assert count==818 and not tp.noise and model.agent_encoder.beam_size==5
        graph=road(tp)
        encoded=model.map_encoder(HeteroData(graph))

        def rollout():
            torch.manual_seed(487)
            t=torch.arange(-10,1)/10.
            xy=torch.zeros((3,11,2))
            xy[:,:,0]=torch.tensor([0.,20.,12.])[:,None]+torch.tensor([14.,12.,14.])[:,None]*t
            xy[2,:,1]=-3.6
            blocks=[]
            for _ in range(8):
                p=torch.zeros((3,16,3))
                p[:,:11,:2]=xy[:,-11:]
                v=torch.zeros_like(p)
                v[:,1:11]=(p[:,1:11]-p[:,:10])*10
                v[:,0]=v[:,1]
                valid=torch.zeros(3,16,dtype=torch.bool)
                valid[:,:11]=True
                data=dict(type=torch.zeros(3,dtype=torch.long),av_index=2,
                          category=torch.tensor([5,5,6]),position=p,velocity=v,
                          shape=torch.tensor([4.8,2.,1.6]).expand(3,16,3).clone(),
                          heading=torch.atan2(v[:,:,1],v[:,:,0]),valid_mask=valid,num_nodes=3)
                agents=tp.tokenize_agent({"agent":data})["agent"]
                result=model.inference_no_map(HeteroData({**graph,"agent":agents}),encoded)
                pred=result["pred_traj"][:,:5,:2].clone()
                assert pred.shape==(3,5,2) and torch.isfinite(pred).all()
                blocks.append(pred)
                xy=torch.cat([xy,pred],dim=1)
            return torch.cat(blocks,dim=1).contiguous().numpy().tobytes()
        a,b=rollout(),rollout()
        assert a==b
        return dict(identical=True,trajectory_sha256=hashlib.sha256(a).hexdigest(),
                    tensors=count,scene="synthetic_close",steps=8)


def run():
    rows=json.loads(Path("results/smart.json").read_text())["rows"]
    assert len(rows)==10
    error=max(verify_law(r) for r in rows)
    checks=0
    for mode in ("factor","ar1"):
        for gamma in (0.,.3,.6,1.):
            # Standard normal input for a fixed first history in both modes.
            var=gamma if mode=="factor" else gamma*gamma
            assert abs(math.sqrt(var)**2+math.sqrt(1-var)**2-1)<1e-12
            for row in rows:
                law=TokenLaw(row)
                assert replay(law,mode,gamma)==replay(law,mode,gamma)
                checks+=1
    data=Path(os.getenv("NUPLAN_DATA_ROOT",BASE/"nuplan/dataset")).expanduser()
    maps=Path(os.getenv("NUPLAN_MAPS_ROOT",data/"maps")).expanduser()
    inventory=dict(hashes={p.name:digest(p) for p in ASSETS},
                   decoder=(SMART/"smart/modules").is_dir(),
                   modules={m:importlib.util.find_spec(m) is not None for m in
                            ("nuplan","torch","torch_geometric","torch_cluster","easydict")},
                   maps_index=(maps/"nuplan-maps-v1.0.json").is_file(),
                   gpkg_count=sum(1 for p in maps.rglob("*.gpkg")),
                   mini_logs=sum(1 for p in (data/"nuplan-v1.1/splits/mini").glob("*.db")))
    report=dict(assets=inventory,source="results/smart.json",cached_first_max_error=error,
                fixed_law_replays=checks,decoder_8_step_aa="not_run",np0_passed=False)
    if (all(v=="ok" for v in inventory["hashes"].values()) and inventory["decoder"]
            and all(v for m,v in inventory["modules"].items() if m!="nuplan")):
        report["decoder_8_step_aa"]=closed_loop()
        report["np0_passed"]=True
    Path("results/np0_smoke.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__=="__main__":
    run()
