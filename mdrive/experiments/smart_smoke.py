"""Check the Bosch decoder on the reference road and one mixed-agent block."""
import json
import sys
from pathlib import Path
from types import ModuleType

import torch
from torch_geometric.data import HeteroData


def radius(x, y, r, batch_x=None, batch_y=None, max_num_neighbors=32):
    # Only for the small CPU fixture. Refuse cases requiring neighbor truncation.
    distances = torch.cdist(y, x, compute_mode="donot_use_mm_for_euclid_dist")
    nearby = distances < r
    if batch_x is not None:
        nearby &= batch_y[:, None] == batch_x
    if (nearby.sum(1) > max_num_neighbors).any():
        raise RuntimeError("Install torch-cluster for capped neighbor lists")
    return nearby.nonzero().T.contiguous()


def radius_graph(x, r, batch=None, loop=False, max_num_neighbors=32):
    dst, src = radius(x, x, r, batch, batch, max_num_neighbors + int(not loop))
    edges = torch.stack((src, dst))
    return edges if loop else edges[:, src != dst]


def load_smart():
    try:
        import torch_cluster
    except ModuleNotFoundError as exc:
        if exc.name != "torch_cluster":
            raise
        print("Neighbor search: torch.cdist (small CPU test only)")
        # SMART imports these two functions directly. Keep the alias local to import.
        fallback = ModuleType("torch_cluster")
        fallback.radius, fallback.radius_graph = radius, radius_graph
        sys.modules["torch_cluster"] = fallback
        try:
            from experiments import smart
        finally:
            del sys.modules["torch_cluster"]
    else:
        print("Neighbor search: torch_cluster", torch_cluster.__version__)
        from experiments import smart
    return smart


def mixed_agents(tp):
    # Car, pedestrian and cyclist on three parallel paths at 10 Hz.
    pos = torch.zeros(3, 16, 3)
    vel = torch.zeros_like(pos)
    vel[:, :11, 0] = torch.tensor([8., 1.3, 4.])[:, None]
    pos[:, :11, 0] = torch.tensor([0., 12., 6.])[:, None] + vel[:, :11, 0] * (torch.arange(-10, 1) / 10.)
    pos[:, :11, 1] = torch.tensor([0., 3.6, -3.6])[:, None]
    valid = torch.zeros(3, 16, dtype=torch.bool)
    valid[:, :11] = True
    dims = torch.tensor([[4.8, 2., 1.6], [.6, .6, 1.75], [1.8, .6, 1.6]])
    agents = dict(type=torch.arange(3), av_index=0, category=torch.tensor([6, 5, 5]),
                  position=pos, velocity=vel, shape=dims[:, None].expand_as(pos).clone(),
                  heading=torch.zeros(3, 16), valid_mask=valid, num_nodes=3)
    origin = pos[:, 10, :2].clone()
    return tp.tokenize_agent({"agent": agents})["agent"], origin


@torch.inference_mode()
def main():
    smart = load_smart()
    tp = smart.TokenProcessor(2048)
    model, count = smart.decoder(tp)
    assert count == 818
    graph = smart.road(tp)
    encoded = model.map_encoder(HeteroData(graph))

    def predict(agents):
        return model.inference_no_map(HeteroData({**graph, "agent": agents}), encoded)

    rows = json.loads(Path("results/smart.json").read_text())["rows"]
    assert len(rows) == 10
    logits = []
    hook = model.agent_encoder.token_predict_head.register_forward_hook(
        lambda module, inputs, output: logits.append(output[0].clone()))
    errors = []
    try:
        for row in rows:
            predict(smart.history(tp, row["u"], row["context"]))
            probs, ids = logits.pop().softmax(0).topk(5)
            assert ids.tolist() == row["support"]
            errors.append((probs / probs.sum() - torch.tensor(row["prob"])).abs().max().item())
    finally:
        hook.remove()
    assert max(errors) < 1e-5, errors
    print(f"Loaded {count} tensors. Matched {len(rows)} cases. Max probability error {max(errors):.3g}")

    agents, origin = mixed_agents(tp)
    torch.manual_seed(487)
    traj = predict(agents)["pred_traj"]
    assert traj.shape == (3, 5, 2) and torch.isfinite(traj).all()
    for name, delta in zip(("vehicle", "pedestrian", "cyclist"), traj[:, -1] - origin):
        print(f"{name} displacement at 0.5 s (m): {delta[0]:.3f}, {delta[1]:.3f}")


if __name__ == "__main__":
    main()
