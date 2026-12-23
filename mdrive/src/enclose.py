"""Build the small C++ kernel inside the experiment timeout."""
from contextlib import contextmanager
import ctypes as ct
from math import hypot, isfinite
import subprocess
import tempfile
from pathlib import Path

SCALE = 1_000_000
CENTER = (350000, 350000, 0, 0, 0, 0)


@contextmanager
def enclosure():
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "wide.so"
        subprocess.run(["c++", "-std=c++17", "-O2", "-fno-fast-math",
                        "-ffp-contract=off", "-fPIC", "-shared", "src/wide.cpp",
                        "-o", str(lib)], check=True, timeout=5)
        fn = ct.CDLL(str(lib)).enclose
        fn.argtypes = [ct.POINTER(ct.c_int), ct.POINTER(ct.c_int),
                       ct.POINTER(ct.c_double)]
        fn.restype = None

        def bounds(box, drivers):
            if len(drivers) == 4:
                drivers = (*drivers, drivers[0], drivers[2])
            assert len(box) == len(drivers) == 6
            assert all(3*SCALE <= z <= 7*SCALE for z in (*drivers[:4:2], *drivers[4:]))
            assert all(1300000 <= t <= 1500000 for t in drivers[1:4:2])
            out = (ct.c_double * 10)()
            fn((ct.c_int * 6)(*box), (ct.c_int * 6)(*drivers), out)
            assert all(map(isfinite, out))
            return list(zip(out[::2], out[1::2]))

        yield bounds


def summary(rows):
    # hypot has <1 ulp error in CPython >=3.10. Pad all reported bounds.
    assert len(rows) == 5
    return (hypot(*(max(abs(a), abs(b)) for a, b in rows[:4])) + 1e-12,
            rows[4][0] - 1e-12)
