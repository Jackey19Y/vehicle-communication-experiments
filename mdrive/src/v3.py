"""Shared V3 interface. All dynamics batches use the compiled kernel."""
import ctypes as ct
from contextlib import contextmanager
from bisect import bisect_left
from itertools import accumulate
import json
import math
from pathlib import Path
import subprocess
import tempfile
from src.v2 import PATHS, REQ, SD, N, K

MENU = [(0,.25,.5),(1,.5,.5),(1,0,.5),(1,.25,.4),(1,.25,.5)]
GROUPS = [(0,),(1,),(2,),(3,4)]
PTR = ct.POINTER(ct.c_double)


def arr(values):
    return (ct.c_double*len(values))(*values)


def output(n):
    return (ct.c_double*n)()


def matrix(rows):
    return arr([v for row in rows for v in row])


def unpack(buf, size):
    assert all(map(math.isfinite, buf))
    return [buf[i:i+size] for i in range(0,len(buf),size)]


@contextmanager
def kernel(extra=None):
    assert __debug__
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp)/"v3.so"
        subprocess.run(["c++","-std=c++17","-O2","-fno-fast-math","-ffp-contract=off",
                        "-fPIC","-shared",extra or "src/v3_gap.cpp","-o",str(lib)],
                       check=True,timeout=5)
        dll=ct.CDLL(str(lib))
        for name,args in [("v3_param_grid","iiipp"),("v3_point_eval","ippp")]:
            fn=getattr(dll,name)
            fn.argtypes=[ct.c_int if a=="i" else PTR for a in args]
            fn.restype=None
        yield dll


def grid(lib,nz=240,nt=40,paths=1,init=None):
    n=nz*nt
    out=output(10*n*paths)
    lib.v3_param_grid(nz,nt,paths,arr(init) if init else None,out)
    rows=unpack(out,10)
    return [rows[i*n:(i+1)*n] for i in range(paths)]


def points(lib,rows,init=None):
    out=output(10*len(rows))
    lib.v3_point_eval(len(rows),matrix(rows),arr(init) if init else None,out)
    return unpack(out,10)


def row(k,d):
    p,u,v=MENU[k]
    return (p,*d,u,v)


def obs(r):
    return [(a+b)/2 for a,b in zip(r[4::2],r[5::2])]


def certify(rows,target=None,sd=SD,gamma=REQ):
    if target is None:
        target=rows
    ranked=sorted((r[1],t[2]) for r,t in zip(rows,target))
    ends=[x for x,_ in ranked]
    lows=list(accumulate((y for x,y in reversed(ranked)), min))[::-1]
    w=max(t[3]-lows[bisect_left(ends,r[0]-2.92642*sd-1e-10)]
          for r,t in zip(rows,target))
    cut=max((x for x,y in ranked if y<gamma+1e-9),default=-1e6)+1.64486*sd+1e-10
    missed=max((t[3] for r,t in zip(rows,target) if r[0]<cut+1.28156*sd+1e-10),
               default=gamma)
    return dict(all=w+1e-8,gate=max(0.,missed-gamma)+1e-8,cut=cut)


def candidates():
    zs=set(range(3000,7001,50))|set(range(3400,4601,5))|set(range(5500,7001,10))
    return [(z/1000,t) for z in sorted(zs) for t in (1.3,1.5)]


def save(tag,value):
    Path(f"results/v3_{tag}.json").write_text(json.dumps(value,allow_nan=False,indent=2)+"\n")


def load(tag):
    return json.loads(Path(f"results/v3_{tag}.json").read_text())


def dist(a,b,rho=0.):
    r=[10*(x-y) for x,y in zip(obs(a),obs(b))]
    return math.hypot(r[0],*((y-rho*x)/math.sqrt(1-rho*rho)
                             for x,y in zip(r,r[1:])))+1e-7
