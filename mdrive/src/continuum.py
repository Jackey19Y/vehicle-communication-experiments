"""One-dimensional score inversion over a continuum of simulator parameters.
q and score bounds are supplied by interval range propagation, not point labels.
"""
from math import sqrt
import numpy as np
from statistics import NormalDist
N=NormalDist()

class Cover:
    def __init__(self,boxes,slopes,sd=.1,alpha=.05,beta=.1):
        # Use the prespecified weighted average (1,2,3,4)/10.
        if not 0<alpha<=beta<.5 or not sd>0:
            raise ValueError('need 0<alpha<=beta<.5')
        self.s=np.array([c['score'] for c in boxes])
        self.q=np.array([c['q'] for c in boxes])
        self.bars=np.array([c['residual'] for c in boxes])
        self.k=np.asarray(slopes,float)
        if not 0. in self.k or self.bars.shape!=(len(boxes),len(slopes),2):
            raise ValueError('wrong slope set or missing zero')
        self.sd=sd*sqrt(.3)
        self.safety=N.inv_cdf(1-alpha/2)*self.sd+1e-10
        self.accuracy=N.inv_cdf(1-beta/2)*self.sd+1e-10
        self.minimum=float(self.q[:,0].min())

    def band(self,observation,radius):
        a,b=observation-radius,observation+radius
        keep=(self.s[:,1]>=a)&(self.s[:,0]<=b)
        if not np.any(keep):return None
        low=np.maximum(a,self.s[keep,0])[:,None]
        high=np.minimum(b,self.s[keep,1])[:,None]
        lo=np.max(self.bars[keep,:,0]+np.minimum(self.k*low,self.k*high),axis=1)
        hi=np.min(self.bars[keep,:,1]+np.maximum(self.k*low,self.k*high),axis=1)
        return float(lo.min()-1e-9),float(hi.max()+1e-9)

    def estimate(self,y):
        b=self.band(y,self.safety)
        return self.minimum if b is None else max(self.minimum,b[0])

    def guaranteed(self):
        # For any two boxes I,J, controlling the observation noise by
        # accuracy leaves only J with score distance <= safety+accuracy.
        # For any slope k, q_i - inferred_j <= (max res_i - min res_j)
        #                                      + k * (s_i - s_j).
        # Here inferred_j is the max of lower affine bounds minimized over
        # the surviving score range. The same inequality holds for every k.
        c=self.safety+self.accuracy
        upper=np.minimum(c,self.s[:,1,None]-self.s[None,:,0])
        lower=np.maximum(-c,self.s[:,0,None]-self.s[None,:,1])
        feasible=lower<=upper+1e-10
        worst=np.full_like(upper,np.inf)
        for z,k in enumerate(self.k):
            diff=self.bars[:,z,1,None]-self.bars[None,:,z,0]+k*(upper if k>=0 else lower)
            worst=np.minimum(worst,diff)
        return float(worst[feasible].max()+1e-8)

    def heldout_check(self,score,truth):
        # On the event |Y-score| <= accuracy the interval requested
        # for the low end of the estimate is enlarged by at most this much.
        band=self.band(score,self.accuracy+self.safety)
        # To bound over-credit probability directly, find the furthest score
        # interval around truth-containing boxes with guaranteed L <= truth.
        safe=[]
        for (slo,shi),bars in zip(self.s,self.bars):
            l,h=slo,shi
            for k,(r,_) in zip(self.k,bars):
                if k>0:h=min(h,(truth-r)/k)
                if k<0:l=max(l,(truth-r)/k)
                if k==0 and r>truth:l=h+1;break
            if l<=h:safe.append((l-self.safety+1e-10,h+self.safety-1e-10))
        covered=0.;last=-float("inf")
        for l,h in sorted(safe):
            a=max(l,last)
            if h>a:covered+=N.cdf((h-score)/self.sd)-N.cdf((a-score)/self.sd)
            last=max(last,h)
        return dict(score=score,truth_m=truth,at_mean=self.estimate(score),
                    over_upper=min(1.,max(0.,1-covered)+1e-8),
                    lower_on_90pct=band[0] if band else None)
