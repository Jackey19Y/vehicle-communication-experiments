"""Finite horizon test of a later braking threshold. There is no vehicle controller here."""
from dataclasses import dataclass
from math import sqrt, fsum, isfinite
from statistics import NormalDist

N = NormalDist()


def norm(x):
    return sqrt(fsum(a*a for a in x))


def dot(a, b):
    return fsum(x*y for x, y in zip(a, b, strict=True))


def power(separation, alpha):
    if not (0 < alpha < 1 and separation >= 0):
        raise ValueError("need 0<alpha<1 and nonnegative separation")
    return N.cdf(N.inv_cdf(alpha) + separation)


def required(alpha, sensitivity):
    if not 0 < alpha < sensitivity < 1:
        raise ValueError("need 0<alpha<sensitivity<1")
    return N.inv_cdf(sensitivity) - N.inv_cdf(alpha)


@dataclass(frozen=True)
class Design:
    """All vectors are known before the encounter. x=1 is the future query.

    low/high: insufficient and clearly sufficient braking thresholds.
    slope: upper bound on change per unit approach. floor: maximum
    background braking (unknown true value between 0 and floor).
    sigma: independent noise SD. bias: bounded mismatch in conditional mean.
    Braking variables use m/s^2, positive means slowing down.
    """
    low: float
    high: float
    slope: float
    floor: tuple
    sigma: tuple
    bias: tuple

    def __post_init__(self):
        if not 0 <= self.low < self.high <= self.slope < float("inf"):
            raise ValueError("nonempty classes require 0<=low<high<=slope")
        if not self.floor or len(self.floor) != len(self.sigma) or len(self.sigma) != len(self.bias):
            raise ValueError("one entry per usable observation")
        if any(not isfinite(x) or x < 0 for z in (self.floor, self.bias, self.sigma) for x in z):
            raise ValueError("bounds must be finite and nonnegative")
        if min(self.sigma) <= 0:
            raise ValueError("noise must have positive SD")

    def h(self, x):
        return max(0., self.high-self.slope*(1-x))

    def low_witness(self, x):
        return min(self.low, self.h(x))

    def shifted(self, x, lag):
        if len(x) != len(self.sigma) or any(not 0 <= a <= 1 for a in x):
            raise ValueError("one normalized exposure in [0,1] per round")
        if not isinstance(lag, int) or lag < 0:
            raise ValueError("lag is a nonnegative integer")
        return tuple(x[t-lag] if t >= lag else 0. for t in range(len(x)))

    def envelopes(self, x, lag):
        z = self.shifted(x, lag)
        # Worst means in the two classes. A common response function realizes
        # each envelope for all t. Nonnegative tests suffice at fixed lag.
        lo = tuple(max(c, min(self.low, self.slope*a))+b
                   for a,c,b in zip(z,self.floor,self.bias))
        hi = tuple(self.h(a)-b for a,b in zip(z,self.bias))
        return lo, hi

    def fixed(self, x, lag=0):
        lo, hi = self.envelopes(x,lag)
        d = tuple(max(0.,h-l)/s for h,l,s in zip(hi,lo,self.sigma))
        D = norm(d)
        w = tuple((v/D/s if D else 0.) for v,s in zip(d,self.sigma))
        return Test(D,w,dot(w,lo))

    def robust_linear(self, x, lags, iters=200):
        """Achievable test for unknown fixed lag. A primal and dual bound
        bracket the best nonnegative linear test, including for releases.
        A finite solver gap cannot inflate the claimed achievable power.
        """
        pairs = [self.envelopes(x,k) for k in lags]
        if not pairs:
            raise ValueError("give at least one lag")
        # Frank-Wolfe in the convex hull of possible mean differences.
        V = [tuple((h-l)/s for h,l,s in zip(H,L,self.sigma)) for _,H in pairs for L,_ in pairs]
        y = min(V, key=lambda v: norm([max(a,0) for a in v]))
        best = Test(0.,(0.,)*len(x),0.)
        upper = float("inf")
        for _ in range(iters):
            pos = tuple(max(a,0.) for a in y)
            length = norm(pos)
            upper = min(upper,length)
            if length < 1e-13:
                break
            v = tuple(a/length for a in pos)
            w = tuple(a/s for a,s in zip(v,self.sigma))
            base = max(dot(w,L) for L,_ in pairs)
            sep = min(dot(w,H) for _,H in pairs)-base
            if sep > best.D:
                best = Test(sep,w,base)
            if upper-best.D < 1e-9:
                break
            atom = min(V,key=lambda a:dot(v,a))
            delta = tuple(a-b for a,b in zip(atom,y))
            left, right = 0., 1.
            for _ in range(42):
                mid = (left+right)/2
                deriv = fsum(max(0.,b+mid*d)*d for b,d in zip(y,delta))
                if deriv < 0:
                    left = mid
                else:
                    right = mid
            y = tuple(b+right*d for b,d in zip(y,delta))
        return best,upper


@dataclass(frozen=True)
class Test:
    D: float
    w: tuple
    base: float

    def tpr(self,alpha=.05):
        return power(self.D,alpha)

    def reject_low(self,y,alpha=.05):
        # Operational rule abstains for D=0. The statistical ROC at D=0
        # uses a randomized coin of rate alpha instead.
        return self.D>0 and dot(self.w,y)-self.base>N.inv_cdf(1-alpha)

    def performance(self,mean,alpha=.05,sd=1.):
        # Acceptance probability assuming projected noise has SD sd.
        return N.cdf((dot(self.w,mean)-self.base-N.inv_cdf(1-alpha))/sd) if self.D>0 else 0.


def bounds(design, paths, lags):
    """Minimax separation endpoints. Upper bound includes all adaptive
    policies whose realized trajectories belong to paths on every history.
    Lower bound comes from committing to one prefix before viewing y.
    """
    if not paths or not lags:
        raise ValueError("empty path or lag family")
    top = min(max(design.fixed(x,k).D for x in paths) for k in lags)
    tests = [design.robust_linear(x,lags)[0] for x in paths]
    idx = max(range(len(paths)), key=lambda i:tests[i].D)
    return idx,tests[idx],top
