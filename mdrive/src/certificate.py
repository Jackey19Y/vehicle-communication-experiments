"""Lower confidence limits for a non-monotone counterfactual response curve.

Each cell encloses all jointly possible (score, response) by bounds on s
and on q-k*s for fixed slopes k. Split the two Gaussian tail probabilities
OFFLINE. These splits are indexed by parameter cells, not by the noisy data.
"""
from statistics import NormalDist
from math import sqrt
import numpy as np

N=NormalDist()
GRID=(.0001,.001,.01,.05,.15,.30,.50,.70,.85,.95,.99,.999,.9999)

class Design:
    def __init__(self,boxes,slopes,sd=.1*sqrt(.3),alpha=.05,beta=.10,grid=GRID):
        if not 0<alpha<=beta<.5 or not sd>0:
            raise ValueError('need positive noise and 0<alpha<=beta<.5')
        self.s=np.array([c['score'] for c in boxes])
        self.q=np.array([c['q'] for c in boxes])
        self.r=np.array([c['residual'] for c in boxes])
        self.k=np.asarray(slopes,float)
        self.grid=np.asarray(grid,float)
        if not (0. in self.k and np.any(self.k<0) and np.any(self.k>0)
                and self.r.shape==(len(boxes),len(slopes),2)):
            raise ValueError('need slopes of both signs with zero')
        if not (np.all((0<self.grid)&(self.grid<1)) and np.all(np.diff(self.grid)>0)):
            raise ValueError("use a sorted grid in (0,1)")
        if not np.isfinite(self.r).all() or not np.isfinite(self.s).all():
            raise ValueError("nonfinite boxes")
        assert np.all(self.s[:,0]<=self.s[:,1]) and np.all(self.r[:,:,0]<=self.r[:,:,1])
        self.sd,self.alpha,self.beta=sd,alpha,beta
        self.n=len(boxes)
        self.minimum=float(self.q[:,0].min())
        self.maximum=float(self.q[:,1].max())
        def radii(p,left):
            return np.array([-sd*N.inv_cdf(float(p*f))+1e-10 for f in (self.grid if left else 1-self.grid)])
        self.am,self.ap=radii(alpha,True),radii(alpha,False)
        self.bm,self.bp=radii(beta,True),radii(beta,False)
        self.base_lo=self.s[:,None,0]-self.s[None,:,1]
        self.base_hi=self.s[:,None,1]-self.s[None,:,0]
        # Relax the pairwise polytope to a band in d = s_i - s_j.
        self.gap=self.r[:,None,:,1]-self.r[None,:,:,0]
        self.active=(self.gap[:,:,self.k==0]).min(axis=2)
        self.p=self.gap[:,:,self.k>0]
        self.pk=self.k[self.k>0]
        self.m=self.gap[:,:,self.k<0]
        self.mk=self.k[self.k<0]
    def caps(self,w):
        """Closed over-approximation to the dangerous differences d.
        Using >= w here makes the test conservative at equality.
        """
        lo=np.maximum(self.base_lo,((w-self.p)/self.pk).max(axis=2))
        hi=np.minimum(self.base_hi,((w-self.m)/self.mk).min(axis=2))
        valid=(lo<=hi+1e-11)&(self.active>=w-1e-11)
        if np.any(valid&(lo<=0)&(hi>=0)):return None
        return np.where(valid&(lo>0),lo,np.inf),np.where(valid&(hi<0),-hi,np.inf)
    def allocate(self,w):
        caps=self.caps(w)
        if caps is None:return None
        pos,neg=caps
        # Positive d forces larger left beta mass at i, negative d
        # forces larger left alpha mass at j. Iterate from the least split.
        a=np.zeros(self.n,dtype=int);b=np.zeros_like(a)
        while True:
            avail=(pos-self.ap[a][None,:]).min(axis=1)
            new_b=np.maximum(b,np.searchsorted(-self.bm,-avail+1e-10))
            # Require B_i contained in A_i. This ensures a surviving cell
            # on the utility event, even with an abstention on empty data.
            new_b=np.maximum(new_b,np.searchsorted(-self.bm,-self.am[a]))
            if new_b.max()>=len(self.grid):return None
            avail=(neg-self.bp[new_b][:,None]).min(axis=0)
            new_a=np.maximum(a,np.searchsorted(-self.am,-avail+1e-10))
            new_a=np.maximum(new_a,np.searchsorted(self.ap,self.bp[new_b]))
            if new_a.max()>=len(self.grid):return None
            if np.array_equal(new_a,a) and np.array_equal(new_b,b):return a,b
            a,b=new_a,new_b
    def solve(self,precision=2e-6):
        if not precision>0:raise ValueError('positive precision required')
        lo=0.;hi=self.maximum-self.minimum+precision
        solution=self.allocate(hi)
        assert solution is not None
        while hi-lo>precision:
            w=(lo+hi)/2;opt=self.allocate(w)
            if opt is None:lo=w
            else:hi=w;solution=opt
        return hi,solution
    def simple_bound(self,allocation):
        """Second, direct upper check. This version only uses one common
        slope per pair, so it is valid for the simpler max-min estimator too.
        """
        a,b=allocation
        if np.any(self.bm[b]>self.am[a]) or np.any(self.bp[b]>self.ap[a]):
            raise ValueError("utility event must lie in coverage event")
        upper=np.minimum(self.base_hi,self.bm[b,None]+self.ap[a][None,:])
        lower=np.maximum(self.base_lo,-self.bp[b,None]-self.am[a][None,:])
        feasible=lower<=upper+1e-9
        worst=np.full_like(upper,np.inf)
        for u,k in enumerate(self.k):
            worst=np.minimum(worst,self.gap[:,:,u]+k*(upper if k>=0 else lower))
        worst[~feasible]=-np.inf
        i,j=np.unravel_index(worst.argmax(),worst.shape)
        return float(worst[i,j]+2e-8),(int(i),int(j))
    def estimate(self,y,allocation):
        """Point estimate using the min over cells of conservative strip
        lower bounds. For this implementation report simple_bound, not the
        possibly smaller min-max objective returned by solve().
        """
        a,_=allocation
        low=np.maximum(y-self.ap[a],self.s[:,0])
        high=np.minimum(y+self.am[a],self.s[:,1])
        alive=low<=high+1e-10
        if not np.any(alive):return self.minimum
        lower=self.r[alive,:,0]+np.minimum(self.k*low[alive,None],self.k*high[alive,None])
        return max(self.minimum,float(lower.max(axis=1).min()-1e-9))
    def check(self,score,truth,allocation):
        """Analytic risk check for a *specified* (score,truth). A union of
        intervals on which at least one surviving cell ensures L<=truth.
        """
        a,_=allocation
        safe=[]
        for i,((lo,hi),bars) in enumerate(zip(self.s,self.r)):
            if np.any(bars[self.k==0,0]>truth):continue
            l=max(lo, np.max((truth-bars[self.k<0,0])/self.k[self.k<0]))
            h=min(hi, np.min((truth-bars[self.k>0,0])/self.k[self.k>0]))
            if l<=h:safe.append((l-self.am[a[i]]+1e-9,h+self.ap[a[i]]-1e-9))
        covered=0.;prev=-float('inf')
        for l,h in sorted(safe):
            lo=max(l,prev)
            if h>lo:covered+=N.cdf((h-score)/self.sd)-N.cdf((lo-score)/self.sd)
            prev=max(prev,h)
        return dict(score=float(score),truth_m=float(truth),at_mean=self.estimate(score,allocation),
                    over_upper=min(self.alpha, max(0.,1.-covered)+1e-8))
