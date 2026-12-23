"""Compare independent scalar and interval implementations, including witnesses."""
from itertools import product
import json
from math import hypot
from pathlib import Path
from statistics import NormalDist

from experiments.wide_ar import PAIR as AR
from experiments.wide_fixed import witness
from experiments.wide_random import PAIR as RANDOM
from experiments.wide_switch import PAIR as SWITCH
from src.enclose import SCALE, enclosure
from src.wide import roll

OLD = (3615000, 1300000, 4324000, 1500000)


def point(path):
    return tuple(x for t in path for x in (t, t))


def scalar(drivers, path):
    def run(i):
        z, T = drivers[2*i:2*i+2]
        inside = drivers[4+i] if len(drivers) == 6 else z
        return roll((z/SCALE, T/SCALE), tuple(v/SCALE for v in path),
                    press_z=inside/SCALE)
    (a, lo), (b, hi) = run(0), run(1)
    return [10*(y-x) for x, y in zip(a, b)] + [hi-lo]


def check(rows, values):
    for (lo, hi), x in zip(rows, values, strict=True):
        assert lo <= x <= hi, (lo, x, hi)


def run():
    audit = json.loads(Path("results/audit.json").read_text())["hard"]["paths"]
    tests = 0
    with enclosure() as bounds:
        for old in audit:
            path = (350000, *(round(float(x)*SCALE) for x in old["path"]))
            values = scalar(OLD, path)
            assert abs(hypot(*values[:4])-old["D"]) < 1e-9
            assert abs(values[-1]-old["contrast_m"]) < 1e-9
            check(bounds(point(path), OLD), values)
            tests += 5

        for drivers in (OLD, RANDOM, AR, SWITCH, witness(460000, -80000)):
            for d, c, b in ((150000, -80000, -80000), (345000, 0, -20000),
                            (545000, 60000, 60000)):
                box = (d, d+5000, c, c+20000, b, b+20000)
                rows = bounds(box, drivers)
                for path in product(*zip(box[::2], box[1::2])):
                    values = scalar(drivers, path)
                    check(rows, values)
                    check(bounds(point(path), drivers), values)
                    tests += 10

        early = point((150000, -80000, -80000))
        late = point((550000, 80000, 80000))
        def distance_lower(drivers):
            rows = bounds(early, drivers)
            return hypot(*(max(0, a, -b) for a, b in rows[:4])) - 1e-12
        old_D = distance_lower(OLD)
        old_gap = bounds(late, OLD)[4][1]
        switch_gap = bounds(late, SWITCH)[4][1]
        assert old_D > 2.92641 and old_gap < .19954 and switch_gap < .225

        # Independent scalar observation H ~ N(T, sd^2), before action one.
        prior = json.loads(Path("results/wide_random.json").read_text())
        assert tuple(prior["drivers"]) == RANDOM
        weak = hypot(prior["D_upper"], .2/1.5)+1e-12
        strong = hypot(distance_lower(RANDOM), .2/.2)-1e-12
        kappa = NormalDist().inv_cdf(.95)+NormalDist().inv_cdf(.90)
        assert weak < 2.92640 < kappa < 2.92641 < strong
    result = dict(containment_checks=tests, original_paths=len(audit),
                  old_D_lower_at_d15_both_negative=old_D,
                  old_gap_upper_m_at_d55_both_positive=old_gap,
                  switch_gap_upper_m_at_d55_both_positive=switch_gap,
                  history_pair=RANDOM, D_upper_with_sd_1_5_s=weak,
                  D_lower_at_d15_both_negative_with_sd_0_2_s=strong)
    print(result)
    Path("results/wide_check.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    run()
