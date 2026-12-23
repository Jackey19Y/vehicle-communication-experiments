"""Sharp one-sided gap inference on a finite public game.

q is one signed response in metres, held fixed for the whole encounter.
An observable edge has a scalar reading Y (in its own units) and a
predictable conditional mean m in [offset+gain*q-minus, offset+gain*q+plus].
Noise is conditionally Gaussian with known sd. See report for hypotheses.
"""
from dataclasses import dataclass
from math import isfinite,sqrt,log
from statistics import NormalDist
from src.game import solve

N=NormalDist()

@dataclass(frozen=True)
class Reading:
    gain: float
    minus: float
    plus: float
    sd: float
    offset: float=0.

    def __post_init__(self):
        if any(not isfinite(t) for t in (self.gain,self.minus,self.plus,self.sd,self.offset)):
            raise ValueError("nonfinite input")
        if min(self.gain,self.minus,self.plus)<0 or self.sd<=0:
            raise ValueError("sign-flip a negative gain; require sd>0 and widths>=0")

    def d(self,slack):
        return max(0.,self.gain*slack-self.minus-self.plus)/self.sd

    def endpoints(self,q):
        return (self.offset+self.gain*q-self.minus,self.offset+self.gain*q+self.plus)

    def pair(self,lower,slack):
        lo0,hi0=self.endpoints(lower)
        lo1,hi1=self.endpoints(lower+slack)
        # Disjoint: closest endpoints. Overlap: a single common mean.
        return hi0,max(hi0,lo1)

def masked(gain,minus,plus,cap,sd,bias=0.,qmin=0.,offset=0.):
    """m=offset+max(c,r)+e, c<=cap, gain*q-minus<=r<=gain*q+plus,
    |e|<=bias. In the full class c=cap is always an admissible witness.
    """
    if min(minus,plus,bias)<0:
        raise ValueError('negative half-width')
    return Reading(gain,minus+bias,max(cap-gain*qmin,plus)+bias,sd,offset)

def cutoffs(alpha=.05,beta=.10,noise='normal'):
    if not (0<alpha<.5 and 0<beta<.5):
        raise ValueError("tail probabilities must be in (0,.5)")
    if noise=='normal':
        return N.inv_cdf(1-alpha),N.inv_cdf(1-beta)
    if noise=='subgaussian':
        return sqrt(2*log(1/alpha)),sqrt(2*log(1/beta))
    raise ValueError("unknown noise class")

def information(root,delta):
    """Value and a deterministic choice on each public node."""
    return solve(root,score=lambda e:e.d(delta)**2)

def optimum(root,qmin,qmax,alpha=.05,beta=.10,noise='normal'):
    """Return a feasible slack from above, and the extremal policy.
    For the full tube model with Gaussian innovations the value is exact.
    Sub-Gaussian mode gives only a sufficient slack.
    """
    if not (isfinite(qmin) and isfinite(qmax) and qmax>qmin):
        raise ValueError('need bounded, nondegenerate interval')
    target=sum(cutoffs(alpha,beta,noise))**2
    hi=qmax-qmin
    if information(root,hi)[0] < target:
        return hi,{}
    lo=0.
    for _ in range(54):
        mid=(hi+lo)/2
        if information(root,mid)[0]>=target:
            hi=mid
        else:
            lo=mid
    return hi,information(root,hi)[1]

class GapBound:
    """Online evaluator. Select fixed delta and public policy before readings.
    A shortfall in information returns the trivial global lower endpoint.
    This is an estimate for the simulated mean effect, not a control command.
    """
    def __init__(self,delta,qmin,qmax,alpha=.05,beta=.10,noise='normal'):
        if not qmin<qmax or not 0<delta<=qmax-qmin:
            raise ValueError('bad interval or slack')
        self.delta,self.qmin,self.qmax=delta,qmin,qmax
        self.za,zb=cutoffs(alpha,beta,noise)
        self.K=self.za+zb
        self.left=self.K**2
        self.numerator=0.
        self.denom=0.
        self.pending=None
        self.complete=False

    def weight(self,r):
        if self.pending is not None:raise RuntimeError('missing prior reading')
        d=r.d(self.delta)
        t=sqrt(self.left)
        w=min(t,d)
        self.pending=(r,w,d>=t)
        return w

    def update(self,y):
        if self.pending is None or not isfinite(y):
            raise ValueError("announce a weight, then supply a finite reading")
        r,w,last=self.pending
        self.pending=None
        self.left=0. if last else max(0.,self.left-w*w)
        self.numerator+=w*(y-r.offset-r.plus)/r.sd
        self.denom+=w*r.gain/r.sd
        self.complete=self.left==0.

    def estimate(self):
        if self.pending is not None or not self.complete or self.denom<=0:
            return self.qmin
        raw=(self.numerator-self.za*self.K)/self.denom
        return min(self.qmax,max(self.qmin,raw))
