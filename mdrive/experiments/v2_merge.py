"""Continuous-box width upper bounds, plus finite-prior admission risks."""
from bisect import bisect_left
import ctypes as ct
from itertools import accumulate
from math import inf, sqrt, isfinite
import subprocess
import tempfile
from pathlib import Path
from src.v2 import PATHS, N, SD, REQ, simulate, score, save

NZ, NT = 96, 10


def cells():
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp)/"gap.so"
        subprocess.run(["c++", "-std=c++17", "-O2", "-fno-fast-math", "-ffp-contract=off",
                        "-fPIC", "-shared", "src/v2_gap.cpp", "-o", str(lib)],
                       check=True, timeout=5)
        fn = ct.CDLL(str(lib)).gap_cell
        fn.argtypes = [ct.c_int]*5+[ct.POINTER(ct.c_double)]
        fn.restype = None
        buf = (ct.c_double*4)()
        result = {}
        for k, path in enumerate(PATHS):
            rows = []
            for i in range(NZ):
                for j in range(NT):
                    fn(k,i,j,NZ,NT,buf)
                    a,b,c,d = buf
                    assert a <= b and c <= d and all(map(isfinite,buf))
                    rows.append((a,b,c,d))
            result[path] = rows
        return result


def certify(rows, target):
    # L(s) = min G_lo among cells with score_hi >= s - r95.
    # Beyond the last cell use global G_hi, so the rule stays monotone.
    ranked = sorted((r[1], t[2]) for r,t in zip(rows,target))
    ends = [x for x,y in ranked]
    lows = list(accumulate((y for x,y in reversed(ranked)), min))[::-1]
    width = max(t[3]-lows[bisect_left(ends,r[0]-2.92642*SD)]
                for r,t in zip(rows,target))
    cut = max((x for x,y in ranked if y < REQ), default=-inf)+1.64486*SD
    assert isfinite(cut) and max(t[3] for t in target) >= REQ
    # Fixed threshold: exclude every cell whose lower score might miss
    # the approval cutoff with probability above 10%.
    missed = [t[3] for r,t in zip(rows,target) if r[0] < cut+1.28156*SD]
    return dict(upper_m=width+1e-9, score_cut=cut,
                fixed_gate_upper_m=max(0.,max(missed)-REQ)+1e-9)


def risk(prob, bad):
    total = sum(prob)
    return dict(approval=total/len(prob),
                worst_false=max(bad), unsafe_given_approval=sum(bad)/total)


def branches(mu, cut):
    # Joint event: Y1 selects small/large AND the weighted score clears cut.
    # Integrate over standardized first noise using midpoint quadrature.
    h = max(-8., min(8., (16.25-mu[0])*10))
    def integral(a,b):
        dx = (b-a)/200
        return dx*sum(N.pdf(x)*N.cdf((score(mu)-cut-x/60)*60/sqrt(13))
                      for x in (a+(j+.5)*dx for j in range(200)))
    return integral(-8,h), integral(h,8)


def run():
    boxes = cells()
    grid = [(3+i/10,1.3+j/40) for i in range(41) for j in range(9)]
    ref = [simulate(theta,"smooth")[1] for theta in grid]
    result = {}
    branch = {}
    for path, rows in boxes.items():
        stats = dict(actual=certify(rows,rows), reference=certify(rows,boxes["smooth"]))
        cut = stats["actual"]["score_cut"]
        p, bad, delta, arm = [], [], [], []
        for theta, gref in zip(grid,ref):
            mu, g, _, _ = simulate(theta,path)
            i = min(NZ-1,int((theta[0]-3)*NZ/4))
            j = min(NT-1,int((theta[1]-1.3)*5*NT))
            a,b,c,d = rows[i*NT+j]
            assert a <= score(mu) <= b and c <= g <= d, (theta,path,a,b,c,d,mu,g)
            p.append(N.cdf((score(mu)-cut)/SD))
            bad.append(p[-1] if g < REQ else 0.)
            delta.append(g-gref)
            if path in ("small","large"):
                arm.append((mu,g,cut))
        branch[path] = arm
        stats.update(risk(p,bad), physical_grid_m=[min(delta),sum(delta)/len(grid),max(delta)])
        assert stats["worst_false"] <= .05
        result[path] = stats
    p, bad, shifts = [], [], []
    for gref, left, right in zip(ref,branch["small"],branch["large"]):
        m,g,c = left
        n,f,d = right
        assert m[0] == n[0]
        a,b = branches(m,c)[0], branches(n,d)[1]
        p.append(a+b)
        bad.append(a*(g<REQ)+b*(f<REQ))
        u = N.cdf((16.25-m[0])*10)
        shifts.append(u*g+(1-u)*f-gref)
    # Common standardized errors give the same score noise on both paths.
    result["adaptive"] = dict(risk(p,bad),
        physical_grid_m=[min(shifts),sum(shifts)/len(grid),max(shifts)],
        **{key:{field:max(result[k][key][field] for k in ("small","large"))
                for field in ("upper_m","fixed_gate_upper_m")}
           for key in ("actual","reference")})
    assert result["adaptive"]["worst_false"] < .0501
    save("merge",dict(cells_per_path=NZ*NT, prior_count=len(grid), g_req=REQ, paths=result))
    for path, r in result.items():
        print(path, r)


if __name__ == "__main__":
    run()
