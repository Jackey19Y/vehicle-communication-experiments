"""Ordered categorical sampling with replayable, per-vehicle random streams."""
from bisect import bisect_right
from itertools import accumulate
from math import isfinite, sqrt
from random import Random
from statistics import NormalDist

N = NormalDist()


class TokenLaw:
    def __init__(self, row):
        triples = sorted(zip(row["endpoint"], row["support"], row["prob"], strict=True))
        x, ids, p = zip(*triples)
        if (not all(map(isfinite, x+p)) or min(p) <= 0 or len(set(ids)) != len(ids)
                or abs(sum(p)-1) > 1e-6):
            raise ValueError("invalid categorical law")
        self.x, self.ids = x, ids
        self.p = [v/sum(p) for v in p]
        self.cdf = [0., *accumulate(self.p)]
        self.cdf[-1] = 1.

    def index(self, u):
        if not 0 <= u <= 1:
            raise ValueError("invalid quantile")
        return min(len(self.p)-1, bisect_right(self.cdf,u)-1)

    def draw(self, u):
        j = self.index(u)
        return self.ids[j], self.x[j]

    def pit(self, token_id, jitter):
        # Do not project out-of-support labels onto the nearest retained token.
        j = self.ids.index(token_id)
        return self.cdf[j]+self.p[j]*jitter


def shocks(seed, vehicle, steps):
    rng = Random(f"{seed}:{vehicle}")
    return [rng.gauss(0.,1.) for _ in range(steps+1)]


def quantiles(noise, gamma, mode="factor"):
    if not 0 <= gamma <= 1 or mode not in ("factor","ar1"):
        raise ValueError("invalid coupling")
    eta = noise[0]
    z = noise[1]
    out = []
    for i,e in enumerate(noise[1:]):
        if mode == "factor":
            z = sqrt(gamma)*eta+sqrt(1-gamma)*e
        elif i:
            z = gamma*z+sqrt(1-gamma**2)*e
        out.append(N.cdf(z))
    return out
