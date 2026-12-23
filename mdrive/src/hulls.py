"""Constructive fixed-path power and pair-witness upper bound.
Numerical optimization only proposes a direction. Support extrema are
always recomputed, so a solver error can only weaken the lower bound.
"""
import numpy as np
from scipy.optimize import minimize
from src.bound import power

def projection(low,high):
    A,B=np.asarray(low,float),np.asarray(high,float)
    if A.ndim!=2 or B.ndim!=2 or min(len(A),len(B))==0 or A.shape[1]!=B.shape[1]:
        raise ValueError("need two nonempty matrices of whitened conditional means")
    # Distance to the convex hull of all differences. Use dual support for verification.
    Z=(B[:,None,:]-A[None,:,:]).reshape(-1,A.shape[1])
    n=len(Z)
    if n==1:
        mu=Z[0];ok=True
    else:
        opt=minimize(lambda v:.5*((v@Z)@(v@Z)),np.full(n,1/n),
            jac=lambda v:Z@(v@Z),method='SLSQP',bounds=[(0,1)]*n,
            constraints=[dict(type='eq',fun=lambda v:v.sum()-1,jac=lambda v:np.ones(n))],
            options={'ftol':1e-14,'maxiter':150})
        ok=bool(opt.success)
        q=np.clip(opt.x,0,1);q=q/q.sum()
        mu=q@Z
    mag=float(np.linalg.norm(mu))
    w=mu/mag if mag>1e-10 else np.zeros_like(mu)
    threshold=float((A@w).max())
    achieved=float((B@w).min()-threshold)
    if achieved<1e-10:
        w=np.zeros_like(mu);threshold=achieved=0.
    return dict(D=achieved,dir=w.tolist(),offset=threshold,
                hull_gap=mag-achieved,solver_ok=ok)

def sandwich(low,high,alpha=.05):
    """Arrays are indexed by path, stable mechanism and sample coordinate."""
    A,B=np.asarray(low,float),np.asarray(high,float)
    if len(A)!=len(B) or A.ndim!=3 or B.ndim!=3:
        raise ValueError("need common path list")
    paths=[projection(a,b) for a,b in zip(A,B)]
    idx=max(range(len(A)),key=lambda i:paths[i]['D'])
    distance=np.linalg.norm(B[:,None,:,:]-A[:,:,None,:],axis=-1)
    hostile=distance.max(axis=0)
    i,j=map(int,np.unravel_index(hostile.argmin(),hostile.shape))
    maxd=float(hostile[i,j])
    assert paths[idx]['D']<=maxd+1e-8
    return dict(achievable=power(paths[idx]['D'],alpha),ceiling=power(maxd,alpha),
                i=i,j=j,path=idx,all_paths=paths,top_D=maxd)
