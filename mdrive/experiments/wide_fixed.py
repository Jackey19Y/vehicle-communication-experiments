"""Any deterministic first action, arbitrary adaptive second timing."""
import json
from pathlib import Path
from src.enclose import CENTER, SCALE, enclosure, summary


def witness(d, c):
    # Empirical fit at lower endpoints. Only the integer output matters.
    x = (d-150000)/SCALE
    z = 4.33793 + .094*x + .058*x*x + (c/SCALE+.08)*(.007+.067*x)
    return (3650000, 1300000, round(SCALE*z), 1500000)


def run():
    worst, least, reference = (0,), (1,), 1.
    volume = count = 0
    with enclosure() as bounds:
        for d in range(150000, 550000, 5000):
            for c in range(-80000, 80000, 20000):
                drivers = witness(d, c)
                reference = min(reference, summary(bounds(CENTER, drivers))[1])
                for b in range(-80000, 80000, 20000):
                    width = 10000 if b >= 40000 and d < 300000 else 20000
                    for u in range(b, b+20000, width):
                        box = (d, d+5000, c, c+20000, u, u+width)
                        D, gap = summary(bounds(box, drivers))
                        worst = max(worst, (D, box, drivers))
                        least = min(least, (gap, box, drivers))
                        count += 1
                        volume += 5000*20000*width
    assert volume == 400000*160000**2
    assert worst[0] < 2.92640 and least[0] > .19945, (worst, least)
    result = dict(first_action="deterministic", second_timing="adaptive",
                  boxes=count, first_action_boxes=640,
                  D_upper=worst[0], gap_lower_m=least[0],
                  reference_lower_m=reference, units_per_one=SCALE,
                  max_D_box_and_drivers=worst[1:], min_gap_box_and_drivers=least[1:])
    print(result)
    Path("results/wide_fixed.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    run()
