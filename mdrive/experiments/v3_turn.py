"""Two-stage conflict occupancy. The intent signal saturates at the entrance."""
from math import sqrt, hypot
from src.v3 import N, save
from src.v2 import smooth
from src.v3_abort import retreat

SD=.12*sqrt(14)/6
BUF=.4


def motion(u,v):
    # Prefix plus constant acceleration from rest. Signal is capped at 1.
    # Integrate the kappa coefficient only; alpha0 adds .5*alpha0*t^2.
    x=b=0.
    coeff=[]
    for i in range(60):
        t=i/20
        s=u*smooth(t) if i<20 else u+v*smooth(t-1) if i<40 else u+v+(t-2)**2
        a=min(s/.7,1.)
        x+=b/20+a/800
        b+=a/20
        if i in (9,19,29):coeff.append(b)
    return x,b,coeff


def values(u,v,a,k):
    x,b,c=motion(u,v)
    # Opponent cannot reach 56 m by t=3 even at a=1.6.
    X=42+4.5*a+x*k
    V=14+3*a+b*k
    def arrival(d):
        return 3+2*(d-X)/(V+sqrt(V*V+2*(a+k)*(d-X)))
    enter=2+sqrt(.7-u-v)
    leave=2+sqrt(4.7-u-v)
    p,q=arrival(56)-leave,enter-arrival(60)
    mu=[14+a*(j+1)/2+k*coef for j,coef in enumerate(c)]
    return p,q,-sum(x*(j+1) for j,x in enumerate(mu))/6


def bounds(u,v):
    # Every arrival decreases in both parameters, and so does the score.
    # Hence corner extrema enclose the continuous boxes.
    grid=[[values(u,v,-.4+.8*i/40,-1.5+2.7*j/60)
           for j in range(61)] for i in range(41)]
    cells=[]
    for i in range(40):
        for j in range(60):
            p,q,s=grid[i][j]
            P,Q,S=grid[i+1][j+1]
            cells.append((max(P,q)-1e-8,max(p,Q)+1e-8,S-1e-8,s+1e-8))
    unsafe=[r for r in cells if r[0]<BUF]
    left=min(r[2] for r in unsafe)-1.96001*SD
    right=max(r[3] for r in unsafe)+1.96001*SD
    upper=max([0.]+[h-BUF+1e-8 for _,h,l,r in cells
                    if r>left-1.28156*SD and l<right+1.28156*SD])
    return dict(cuts=[left,right],width=upper,max_M=max(r[1] for r in cells),
                min_M=min(r[0] for r in cells),max_opponent_first=grid[-1][-1][1])


def run():
    # At fixed u=.25, choose the extra .25 when Y1<14.
    plans=[(.25,0),(.25,.25)]
    arms=[bounds(*p) for p in plans]
    # Exact conditional integral given the standardized first error.
    def risk(a,k):
        total=bad=0.
        for arm,(u,v) in enumerate(plans):
            p,q,m=values(u,v,a,k)
            left,right=arms[arm]["cuts"]
            h=max(-8,min(8,-(a*.5+k*motion(u,v)[2][0])/.12))
            l,r=(-8,h) if arm else (h,8)
            step=(r-l)/160
            val=0.
            for i in range(160):
                x=l+(i+.5)*step
                z=m-.12*x/6
                sd=.12*sqrt(13)/6
                val+=step*N.pdf(x)*(N.cdf((left-z)/sd)+N.cdf((z-right)/sd))
            total+=val
            if max(p,q)<BUF:bad+=val
        return total,bad
    prior=[risk(-.4+i*.04,-1.5+j*.09) for i in range(21) for j in range(31)]
    mass=sum(x for x,y in prior)
    wait=bounds(0,0)
    # Four fixed opponents. Worst entry over all actions occurs at zero creep
    # for k<0. If even that action has no adequate driver, LB is zero.
    low=[(0.,0.),(.01,0.)]
    high=[(-.4,-1.5),(-.39,-1.49)]
    min_margin=min(values(0,0,*p)[0] for p in high)
    # u=0 gives no precommit kappa signal. Check the extreme slowest driver.
    null_max=max(values(0,0,-.4,-1.5)[0],values(0,0,.4,1.2)[1])
    # At u1=.25, kappa remains hard to distinguish under either continuation.
    # Scan pairs sharing alpha. Power bound for any continuation follows
    # from monotonic signal coefficients and margin for kappa <= 0.
    best=(0.,None)
    for a in (-.4,-.38,-.36,-.34):
        for j in range(1,151):
            k=-j/100
            if values(.25,.25,a,k)[0]>=BUF-1e-7:continue
            for h in (-1.5,-1.49):
                gap=values(.25,0,a,h)[0]-BUF
                D=hypot(*motion(.25,.25)[2])*abs(h-k)/.12
                if D<2.92639 and gap>best[0]:best=(gap,[(a,k),(a,h),D])
    assert max(y for x,y in prior)<=.0501
    result=dict(arms=arms,wait=wait,wait_true_max=null_max,retreat=retreat(),
                adaptive_upper=max(x["width"] for x in arms),
                fixed_first_lower=best,unrestricted_lower=0.,
                mixture_screen=dict(low=low,high=high,minimum_high=min_margin),
                approval=mass/len(prior),conditional_risk=sum(y for x,y in prior)/mass,
                worst_false=max(y for x,y in prior))
    print(result)
    save("turn",result)


if __name__=="__main__":
    run()
