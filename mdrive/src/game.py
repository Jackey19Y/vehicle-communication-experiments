"""Finite, perfect-information game for a binary response question.
The public tree must be fixed before observing the noisy response. It is
NOT a collision checker. All its actions must be independently admissible.
"""
from dataclasses import dataclass
from math import sqrt, isfinite
from statistics import NormalDist

N = NormalDist()

@dataclass(frozen=True)
class Block:
    """All fields except normalized exposure (in maker below) are in m/s^2.
    minus/plus bound the amount by which probe demand can fall below or
    exceed the reference demand. cap upper bounds background braking.
    """
    minus: float
    plus: float
    cap: float
    sd: float
    bias: float = 0.

    def __post_init__(self):
        values=(self.minus,self.plus,self.cap,self.sd,self.bias)
        if any(not isfinite(x) or x<0 for x in values) or not self.sd:
            raise ValueError("nonnegative finite widths and strictly positive noise required")

    def endpoints(self,low,high):
        if not 0 <= low < high < float('inf'):
            raise ValueError("bad hypotheses")
        return max(self.cap,low+self.plus)+self.bias, max(0.,high-self.minus)-self.bias

    def separation(self,low,high):
        u,l=self.endpoints(low,high)
        return max(0.,l-u)/self.sd

    def witnesses(self,low,high):
        """A single pair of demand maps for the whole tree, realized at q=low/high.
        Equalize means where intervals overlap, never change q mid-episode.
        """
        self.endpoints(low,high)
        r1=max(0.,high-self.minus)
        r0=min(r1,low+self.plus)
        a,b=max(self.cap,r0),max(self.cap,r1)
        bias=min(self.bias,(b-a)/2)
        return (r0,r1),(a+bias,b-bias)

def approach(x,cap,sd=.18,bias=.05,slope=2.,overshoot=0.):
    if not 0<=x<=1:
        raise ValueError("invalid exposure")
    return Block(slope*(1-x),overshoot*(1-x),cap,sd,bias)

@dataclass(frozen=True)
class Node:
    """owner is 'ego', 'context' or 'end'. Edges are (label, optional block, successor).
    Observable context choices may depend on all past observations.
    """
    owner: str = 'end'
    edges: tuple = ()

    def __post_init__(self):
        if self.owner not in ('ego','context','end') or bool(self.edges)==(self.owner=='end'):
            raise ValueError('invalid node or no successors')
        if len({e[0] for e in self.edges})!=len(self.edges):
            raise ValueError('duplicate edge label')

def solve(tree,low=.8,high=1.6,score=None):
    """Backward recursion. Returns cumulative squared separation and choices.
    Optional score() supplies nonnegative information for a specified model pair.
    """
    if score is None:
        score=lambda b:b.separation(low,high)**2
    value={}; strategy={}
    def calc(n):
        if id(n) in value:
            return value[id(n)]
        if n.owner=='end':
            return 0.
        options=[]
        for name,block,child in n.edges:
            stage=score(block) if block is not None else 0.
            if stage<0 or not isfinite(stage):
                raise ValueError("bad information")
            options.append((stage+calc(child),name))
        select=max if n.owner=='ego' else min
        v,k=select(options,key=lambda e:e[0])
        strategy[id(n)]=k
        value[id(n)]=v
        return v
    return calc(tree),strategy

class Detector:
    """Cap the predictable quadratic variation at the certified budget.
    Call weight() BEFORE viewing each observation. A zero budget abstains.
    """
    def __init__(self,V,low=.8,high=1.6):
        if V<0 or not isfinite(V):
            raise ValueError('bad budget')
        self.V=self.left=V
        self.low,self.high=low,high
        self.stat=0.
        self.pending=None

    def weight(self,block):
        if self.pending is not None:
            raise RuntimeError('previous measurement missing')
        w=min(block.separation(self.low,self.high),sqrt(self.left))
        self.pending=(w,block)
        return w

    def observe(self,y):
        if self.pending is None or not isfinite(y):
            raise ValueError("invalid observation or unannounced weight")
        w,block=self.pending
        self.pending=None
        u,_=block.endpoints(self.low,self.high)
        self.stat+=w*(y-u)/block.sd
        self.left=max(0.,self.left-w*w)

    def decide(self,alpha=.05):
        if not 0<alpha<1:
            raise ValueError("bad level")
        if not self.V or self.pending is not None or self.left>1e-10*self.V:
            return "abstain"
        return "evidence" if self.stat>sqrt(self.V)*N.inv_cdf(1-alpha) else "abstain"

def min_budget(tree_for_budget,budgets,required_D,low=.8,high=1.6):
    """Search an ordered list. Returning None means target not certified."""
    for b in sorted(budgets):
        V,_=solve(tree_for_budget(b),low,high)
        if V>=required_D*required_D:
            return b
    return None
