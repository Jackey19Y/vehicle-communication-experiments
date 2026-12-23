"""Stationary AR(1) observation errors with unchanged marginal variance."""
import json
from math import hypot, sqrt
from pathlib import Path
from experiments.wide_random import certify

RHO = .7
PAIR = (3700000, 1300000, 4497000, 1500000)


def innovations(rows):
    # All four input intervals are differences in units of marginal SD.
    # Bound each causal innovation before taking the Euclidean norm.
    terms = [max(map(abs, rows[0]))]
    for (a, b), (c, d) in zip(rows[:3], rows[1:4]):
        terms.append(max(abs(c-RHO*b), abs(d-RHO*a))/sqrt(1-RHO**2))
    assert max(terms) < 10
    return hypot(*terms)+1e-10, rows[4][0]-1e-12


if __name__ == "__main__":
    result = certify(PAIR, .220, innovations)
    result.update(rho=RHO, marginal_sd_mps=.1)
    print(result)
    Path("results/wide_ar.json").write_text(json.dumps(result, indent=2)+"\n")
