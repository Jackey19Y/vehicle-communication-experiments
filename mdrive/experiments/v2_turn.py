"""Two-sided fixed-gate NP experiment in conflict time, independent of IDM."""
from src.v2 import N, K, save

SIGMA = .45
RADIUS = .8  # sum of the two half-durations


def power(d, c):
    return N.cdf((d-c)/SIGMA)+N.cdf((-d-c)/SIGMA)


def root(f):
    lo, hi = 0., 5.
    assert f(lo) < 0 < f(hi)
    for _ in range(60):
        mid = (lo+hi)/2
        if f(mid)>0:
            hi = mid
        else:
            lo = mid
    return (lo+hi)/2


def run():
    # Ego creeps for 1 s at .8 m/s. The latest available reading is at .8 s.
    slack = 1.2-.8-.8*.2-.8**2/(2*3)
    assert slack > 0
    # Opponent's ETA center = 4.5+d. Time margin = |d|-.8.
    # At the boundary the closed occupancy intervals touch (unsafe).
    c = root(lambda x:.05-power(RADIUS,x))
    width = root(lambda w:power(RADIUS+w,c)-.9)
    assert abs(power(RADIUS,c)-.05)<1e-10 and RADIUS+width < 2.5
    rows = []
    for label, d in [("rush",-1.8),("blocked",0.),("yield",1.8)]:
        start, end = 4.2+d, 4.8+d
        ok = end<4 or start>5
        assert ok == (abs(d)>RADIUS)
        rows.append(dict(mode=label,B=[start,end],safe=ok,p=power(d,c)))
    # Illustrative prior, including the boundary cases to exercise both tails.
    prior = [i/10 for i in range(-25,26)]
    total = sum(power(x,c) for x in prior)
    risk = sum(power(x,c) for x in prior if abs(x)<=RADIUS)/total
    # A single observed ETA, no learning of d beyond this Gaussian channel.
    result = dict(sigma_s=SIGMA,slack_m=slack,ego=[4,5],cases=rows,
                  cutoff_s=c, fixed_gate_width_s=width,
                  one_sided_lower_s=K*SIGMA,approval=total/len(prior),
                  unsafe_given_approval=risk,worst_false=power(RADIUS,c))
    print(result)
    save("turn",result)


if __name__=="__main__":
    run()
