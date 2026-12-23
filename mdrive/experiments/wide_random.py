"""A single pair for the entire action domain, including randomized starts."""
from itertools import product
import json
from pathlib import Path
from src.enclose import CENTER, SCALE, enclosure, summary

PAIR = (3700000, 1300000, 4388500, 1500000)


def certify(drivers, target, distance=summary):
    worst, least = (0,), (1,)
    count = volume = 0
    with enclosure() as bounds:
        reference = summary(bounds(CENTER, drivers))[1]
        # Refine only boxes too loose to decide either inequality.
        pending = [(d, d+10000, c, c+40000, b, b+40000)
                   for d in range(150000, 550000, 10000)
                   for c, b in product(range(-80000, 80000, 40000), repeat=2)]
        while pending:
            box = pending.pop()
            D, gap = distance(bounds(box, drivers))
            d, e, c, f, b, g = box
            if D >= 2.92640 or gap <= target:
                assert e-d > 1250, (box, D, gap)
                axes = [((a, (a+h)//2), ((a+h)//2, h))
                        for a, h in ((d, e), (c, f), (b, g))]
                pending.extend(x+y+z for x, y, z in product(*axes))
                continue
            worst = max(worst, (D, box))
            least = min(least, (gap, box))
            count += 1
            volume += (e-d)*(f-c)*(g-b)
    assert volume == 400000*160000**2
    return dict(first_action="randomized", second_timing="adaptive",
                  boxes=count, drivers=drivers, units_per_one=SCALE,
                  D_upper=worst[0], gap_lower_m=least[0],
                  reference_lower_m=reference,
                  max_D_box=worst[1], min_gap_box=least[1])


def run():
    result = certify(PAIR, .18325)
    print(result)
    Path("results/wide_random.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    run()
