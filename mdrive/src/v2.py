"""Discrete commitment-gap experiments for IDEA_v2. SI units."""
import json
from math import sqrt
from pathlib import Path
from statistics import NormalDist
from src.mridm import accel, effective_gap

N = NormalDist()
K = N.inv_cdf(.95) + N.inv_cdf(.90)
REQ = 16*.2 + 128/5 - 128/7
PATHS = ("smooth", "early", "wait", "small", "large")
SD = .1*sqrt(14)/6


def save(name, data):
    Path(f"results/v2_{name}.json").write_text(
        json.dumps(data, indent=2, allow_nan=False)+"\n")


def smooth(u):
    return u**3*(10-15*u+6*u*u)


def segments(path):
    if path == "smooth":
        return [(2, .5)]
    first, second = {"early": (.5, 0), "wait": (0, .5),
                     "small": (.25, .15), "large": (.25, .25)}[path]
    return [(1, first), (1, second)]


def controls(path):
    y, a, j, slack = 3.6, 0., 0., 10.
    for duration, d in segments(path):
        a = max(a, 10*d/sqrt(3)/duration**2)
        j = max(j, 60*d/duration**3)
        # On each subinterval use the smallest offset and largest inward speed.
        for k in range(100):
            u = min(max(.5, k/100), (k+1)/100)
            v = 30*u*u*(1-u)**2*d/duration
            slack = min(slack, y-d*smooth((k+1)/100)-.2*v-v*v/6-2.9)
        y -= d
    assert a <= 3 and j <= 30 and slack > 0
    return dict(peak_a=a, peak_jerk=j, end_y=y, end_v=0, slack_lower_m=slack)


def lateral(path, t):
    if path == "old":
        return .35*(int(t)+smooth3(t-int(t)))
    d = 0.
    for duration, width in segments(path):
        d += width*smooth(min(1, max(0, t/duration)))
        t -= duration
    return d


def smooth3(u):
    return u*u*(3-2*u)


def simulate(theta, path, init=(12.,65.,16.,16.,16.,3.6), hold=False):
    z, T = theta
    g0, l0, v, ve, vl, y0 = init
    x, obs, gaps = 0., [], []
    yc = y0-lateral(path, 2)
    for i in range(81):
        t = i/20
        r = max(0., t-2)
        a, b = (0., 0.) if i < 40 else (-1.3, 1.6)
        g = g0+ve*t+a*r*r/2-x
        if i >= 40:
            gaps.append(g)
        if i == 80:
            break
        if i < 40:
            y = y0-lateral(path, t)
        else:
            f = smooth3 if path == "old" else smooth
            y = yc if hold else yc-(yc-1.8)*f(r/2)
        assert g > 0 and l0+vl*t+b*r*r/2 > x
        acc = min(accel(effective_gap(g,y,z), v, ve+a*r, a, T=T),
                  accel(l0+vl*t+b*r*r/2-x, v, vl+b*r, b, T=T))
        vn = v+acc/20
        x += (v+vn)/40
        v = vn
        if i in (9,19,29):
            obs.append(v)
    return obs, min(gaps), gaps[-1], 2+gaps.index(min(gaps))/20


def score(obs):
    return -sum(k*x for k, x in enumerate(obs, 1))/6
