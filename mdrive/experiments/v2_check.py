"""Independently enclose the selected lower-bound witnesses."""
import ctypes as ct
import json
from math import hypot
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
from src.v2 import PATHS, simulate, REQ, save
from experiments.v2_lower import LAM, excess


def run():
    lower = json.loads(Path("results/v2_lower.json").read_text())
    checked = {}
    with TemporaryDirectory() as tmp:
        lib = Path(tmp)/"gap.so"
        subprocess.run(["c++","-std=c++17","-O2","-fno-fast-math","-ffp-contract=off",
                        "-shared","-fPIC","src/v2_gap.cpp","-o",str(lib)],check=True,timeout=5)
        fn = ct.CDLL(str(lib)).gap_point
        fn.argtypes = [ct.c_int]*3+[ct.POINTER(ct.c_double)]
        fn.restype = None

        def point(theta,k):
            out = (ct.c_double*10)()
            fn(k,*(round(v*100) for v in theta),out)
            obs,g,_,_ = simulate(theta,PATHS[k])
            rows = list(zip(out[2::2],out[3::2]))
            for (l,h),v in zip(rows,[g,*obs]):
                assert l-1e-11<=v<=h+1e-11
            return rows

        for key in ("actual","reference","threshold"):
            source = lower[key]
            tests = []
            for item in [source["pair"],*source["mixture"]["components"]]:
                ds,gaps = [],[]
                for k in range(len(PATHS)):
                    a,b = point(item["low"],k),point(item["high"],k)
                    ds.append(10*hypot(*(max(abs(l-y),abs(h-x)) for
                              (l,h),(x,y) in zip(a[1:],b[1:])))+1e-10)
                    if key=="threshold":
                        assert a[0][1] < REQ
                    gaps.append(b[0][0]-(REQ if key=="threshold" else a[0][1])-1e-10)
                gap = gaps[0] if key=="reference" else min(gaps)
                assert gap>=item[key],(gap,item)
                tests.append(ds)
            one,x,y=tests
            assert max(one)<2.92640
            x,y=([excess(d) for d in ds] for ds in (x,y))
            power=.05*LAM+max(max(u+v for u,v in zip(x,y)),max(x[3:])+max(y[3:]))/2
            assert power<.899999
            checked[key]=dict(max_pair_D=max(one),mixture_power_upper=power+1e-8,
                              lower_m=source["lower_m"])
    save("check",checked)
    print(checked)


if __name__=="__main__":
    run()
