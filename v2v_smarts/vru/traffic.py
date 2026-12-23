"""SMART on Waymo lane centres and crosswalks near the north arm."""
import numpy as np
import torch
from torch_geometric.data import HeteroData

from experiments import smart
from smarts_adapter import signal_colors

ORIGIN = np.array([-7788.5, -6691.0])
VRU = (2313, 2320, 2401)
PREFIX = 'history-vehicle-'


def map_graph(tp, rec):
    # Codes from SMART data_preprocess.py. Centre each graph before float32 conversion.
    lanes, polygons, points, kinds, headings, indices = [], [], [], [], [], []
    for f in rec.map_features:
        if f.HasField('lane'):
            line, kind, poly = f.lane.polyline, 16, int(f.lane.type == 3)
        elif f.HasField('crosswalk'):
            line, kind, poly = f.crosswalk.polygon, 15, 3
        else:
            continue
        xy = np.array([(p.x, p.y) for p in line]) - ORIGIN
        if len(xy) < 3 or np.linalg.norm(xy, axis=1).min() > 85:
            continue
        if poly == 3:
            xy = np.vstack([xy, xy[0]])
        ds = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        if ds[-1] < 3:
            continue
        pts = np.column_stack([np.interp(np.arange(0, ds[-1], .5), ds, v) for v in xy.T])
        dx, dy = np.gradient(pts, axis=0).T
        headings.extend(np.arctan2(dy, dx))
        points.extend(pts)
        kinds.extend([kind] * len(pts))
        indices.extend([len(lanes)] * len(pts))
        lanes.append(f.id)
        polygons.append(poly)
    assert 590 in lanes and 449 in lanes
    data = {'map_polygon': dict(type=torch.tensor(polygons), num_nodes=len(lanes),
                                light_type=torch.full((len(lanes),), 3)),
            'map_point': dict(type=torch.tensor(kinds), position=torch.Tensor(np.array(points)),
                              orientation=torch.Tensor(np.array(headings))),
            ('map_point','to','map_polygon'): dict(edge_index=torch.stack(
                [torch.arange(len(points)), torch.tensor(indices)]))}
    return smart.tokenize_graph(tp, data), lanes


class Traffic:
    def __init__(self, rec):
        self.rec = rec
        self.tp = smart.TokenProcessor(2048)
        self.model, count = smart.decoder(self.tp)
        assert count == 818 and not self.tp.noise
        self.graph, self.lanes = map_graph(self.tp, rec)
        self.cache = {}
        self.types = {t.id: t.object_type - 1 for t in rec.tracks}

    @torch.inference_mode()
    def plan(self, history, clock, seed, targets=VRU, signals=None):
        # Stable order. Keep only context actors observed over the full past second.
        common = set.intersection(*(set(frame) for frame in history))
        assert len(history) == 11 and common.issuperset((0, *targets))
        distance = lambda k: np.linalg.norm(history[-1][k][:2] - ORIGIN)
        others = sorted(common.difference((0, *targets)), key=lambda k: (distance(k), k))
        ids = [0, *targets] + [k for k in others if distance(k) < 55][:28]
        n = len(ids)
        states = np.array([[frame[k] for frame in history] for k in ids])
        pos = torch.zeros(n, 16, 3)
        vel = torch.zeros_like(pos)
        heading = torch.zeros(n, 16)
        shape = torch.zeros_like(pos)
        pos[:, :11, :2] = torch.Tensor(states[:, :, :2] - ORIGIN)
        heading[:, :11] = torch.Tensor(states[:, :, 2])
        speed = torch.Tensor(states[:, :, 3])
        vel[:, :11, 0] = speed * heading[:, :11].cos()
        vel[:, :11, 1] = speed * heading[:, :11].sin()
        shape[:, :11, :2] = torch.Tensor(states[:, :, [5, 4]])
        shape[:, :11, 2] = 1.6
        valid = torch.zeros(n, 16, dtype=torch.bool)
        valid[:, :11] = True
        agents = dict(type=torch.tensor([0]+[self.types[i] for i in ids[1:]]),
                      av_index=0, category=torch.tensor([6]+[5]*(n-1)),
                      position=pos, velocity=vel, shape=shape, heading=heading,
                      valid_mask=valid, num_nodes=n)
        a = self.tp.tokenize_agent({'agent': agents})['agent']
        colors = signal_colors(self.rec, clock) if signals is None else signals
        # Flow green/yellow/red/unknown -> SMART stop/go/caution/unknown.
        lights = tuple((1, 2, 0, 3)[colors.get(k, 3)] for k in self.lanes)
        self.graph['map_polygon']['light_type'] = torch.tensor(lights)
        if lights not in self.cache:
            self.cache[lights] = self.model.map_encoder(HeteroData(self.graph))
        torch.manual_seed(seed)
        out = self.model.inference_no_map(HeteroData({**self.graph, 'agent': a}), self.cache[lights])
        selected = slice(1, 1+len(targets))
        xy = out['pred_traj'][selected].numpy() + ORIGIN
        yaw = out['pred_head'][selected].numpy()
        assert xy.shape == (len(targets), 5, 2) and np.isfinite(xy).all() and np.isfinite(yaw).all()
        return xy, yaw, ids, states, out['next_token_idx'][selected, 0].tolist()
