"""Bounds for a library of persistent response mechanisms.
Columns in means are whitened observations. Scores are credited extra gap in m.
Pairwise converse uses the same mechanism pair across the complete path menu.
"""
import numpy as np
from scipy.optimize import minimize
from src.credit import cutoffs
from src.hulls import projection
from statistics import NormalDist
N=NormalDist()

def affine(m,q,alpha=.05,beta=.1):
    """Minimize residual range plus K*noise via a tiny cone program.
    Feasibility uses a recomputed objective, not the optimizer's claim.
    """
    m,q=np.asarray(m,float),np.asarray(q,float)
    za,zb=cutoffs(alpha,beta); K=za+zb
    # Bounds lo <= q-Mw <= hi. The normal vector is unconstrained.
    def constraints(x):
        w=x[:-2];lo,hi=x[-2:];res=q-m@w
        return np.r_[res-lo,hi-res]
    jacobian=np.block([[-m,-np.ones((len(q),1)),np.zeros((len(q),1))],
                       [m,np.zeros((len(q),1)),np.ones((len(q),1))]])
    def f(x):
        return x[-1]-x[-2]+K*np.linalg.norm(x[:-2])
    def gradient(x):
        return np.r_[K*x[:-2]/max(1e-15,np.linalg.norm(x[:-2])),-1.,1.]
    d=m.shape[1]
    initial=np.r_[np.zeros(d),q.min(),q.max()]
    dist=np.linalg.norm(m[:,None,:]-m[None,:,:],axis=-1)
    # No linear score helps if the pair spanning the range is already too close.
    if float(dist[q.argmin(),q.argmax()])<=K:
        w=np.zeros(d);status='constant_optimal'
    else:
        res=minimize(f,initial,jac=gradient,method='SLSQP',
                     constraints=[dict(type='ineq',fun=constraints,jac=lambda x:jacobian)],
                     options={'ftol':1e-10,'maxiter':120})
        w=res.x[:-2];status='ok' if res.success else 'approx'
    if not np.isfinite(w).all() or np.ptp(q-m@w)+K*np.linalg.norm(w)>=np.ptp(q)-1e-9:
        w=np.zeros(d)
    u=q-m@w;sd=float(np.linalg.norm(w))
    return dict(weights=w.tolist(),offset=float(u.min()-za*sd),sd=sd,
                slack=float(np.ptp(u)+K*sd),status=status)

def lower(m,q,alpha=.05,beta=.1):
    """m[path,mechanism,observation], with common available paths.
    Strict inequality is essential: power exactly 1-beta is allowed.
    """
    K=sum(cutoffs(alpha,beta))
    top=np.linalg.norm(m[:,:,None,:]-m[:,None,:,:],axis=-1).max(0)
    possible=np.where(top<K-1e-10,np.abs(q[:,None]-q[None,:]),0.)
    i,j=map(int,np.unravel_index(possible.argmax(),possible.shape))
    return float(possible[i,j]),(i,j),float(top[i,j])

def finite(m,q,alpha=.05,beta=.1,rho=0.,floor=0.):
    """Invert one size-alpha test per driver; at most one true null.
    Power via the union bound over all dangerously low q. Never use
    these guarantees as if unseen drivers were members of the library.
    """
    q=np.asarray(q,float);m=np.asarray(m,float)
    if rho<0:raise ValueError('rho must be nonnegative')
    za=N.inv_cdf(1-alpha)
    cache={}
    for w in sorted(set(np.abs(q[:,None]-q[None,:]).ravel())):
        if w<floor:continue
        more=(q[None,:]-q[:,None])>w
        tests=[];risk=np.zeros(len(q))
        for i,alternatives in enumerate(more):
            if not alternatives.any():
                tests.append(None);continue
            key=(i,tuple(alternatives))
            if key not in cache:cache[key]=projection(m[[i]],m[alternatives])
            p=cache[key]
            if not p['D']>0:
                risk[alternatives]+=1.;tests.append(None);continue
            v=np.array(p['dir'])
            ds=(m[alternatives]-m[i])@v
            risk[alternatives]+=np.array([N.cdf(za+2*rho-d) for d in ds])
            tests.append(dict(w=v.tolist(),threshold=float(za+rho+v@m[i])))
        if max(risk)<=beta:
            return dict(slack=float(w),risk_upper=risk.tolist(),tests=tests)
    raise AssertionError("trivial range must be attained")

def invert(y,q,rule):
    kept=[x for x,test in zip(q,rule['tests'],strict=True)
          if test is None or np.dot(y,test['w'])<=test['threshold']]
    return min(kept) if kept else max(q)

def evaluate(m,q,alpha=.05,beta=.1,include_finite=True):
    q=np.asarray(q,float);m=np.asarray(m,float)
    lb,pair,D=lower(m,q,alpha,beta)
    paths=[affine(a,q,alpha,beta) for a in m]
    i=min(range(len(m)),key=lambda j:paths[j]['slack'])
    ub=paths[i]['slack']
    result=dict(span=float(np.ptp(q)),lower=lb,pair=pair,D=D,affine=ub,path_affine=i,
                fixed_slacks=[p['slack'] for p in paths],rule_affine=paths[i])
    if include_finite:
        # If pairwise converse achieves the full span, return the constant.
        if lb>=np.ptp(q)-1e-10:
            f=dict(slack=float(np.ptp(q)),tests=[None]*len(q),risk_upper=[0.]*len(q));j=0
        else:
            rules=[finite(a,q,alpha,beta,floor=lb) for a in m]
            j=min(range(len(m)),key=lambda k:rules[k]['slack']);f=rules[j]
        result.update(discrete=f['slack'],rule_finite=f,path_finite=j)
        ub=min(ub,f['slack'])
    assert lb<=ub+1e-8
    result.update(upper=ub,gap=max(0.,ub-lb))
    return result
