"""Jerk-limited stop after latency. Positive displacement points inward."""
from math import sqrt
from src.v2 import smooth


def stop(v,a):
    if v<=0 and v+max(a,0)**2/60<=0:
        return 0.
    s=(a+3)/30
    end=v+a*s-15*s*s
    if end<=0:
        s=(a+sqrt(max(0.,a*a+60*v)))/30
    return max(0.,v*s+a*s*s/2-5*s**3+max(end,0)**2/6)


def retreat():
    # Stop distance is increasing in both inputs. For continuation of any
    # feasible quintic, maximum braking cannot travel past its planned
    # endpoint before stopping (the scheduled jerk and acceleration are feasible).
    # Frozen-speed envelope: if segment is inward, y >= 3.1+d*(1-F).
    # The worst over d is at 0 or .5 by convexity of stopping distance.
    # Outward segments can have positive acceleration near their end.
    margin=.2
    n=4000
    for k in range(n):
        a,b=k/n,(k+1)/n
        u=min(max(.5,a),b)
        v=15*u*u*(1-u)**2
        acc=max(0.,30*b*(1-a)*(1-2*a))
        margin=min(margin,.7-.5*smooth(b)-.2*v-stop(v,acc))
        # Outward: frozen positive speed is zero, y >= 3.1.
        margin=min(margin,.2-stop(0,3))
    assert margin>1e-7 and 5/sqrt(3)<3
    return dict(continued=.2-1e-10,frozen=margin-1e-9,subintervals=n)
