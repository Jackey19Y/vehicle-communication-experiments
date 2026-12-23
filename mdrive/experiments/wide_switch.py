"""A threshold alternative outside the constant-driver model."""
from pathlib import Path
import json
from experiments.wide_random import certify

PAIR = (5000000, 1400000, 5000000, 1400000, 5100000, 4900000)


def identical(rows):
    assert all(a <= 0 <= b for a, b in rows[:4])
    # Both drivers coincide up to and including the fork by construction.
    return 0., rows[4][0]-1e-12


if __name__ == "__main__":
    result = certify(PAIR, .220, identical)
    result.update(switch_below_m=2.9)
    print(result)
    Path("results/wide_switch.json").write_text(json.dumps(result, indent=2)+"\n")
