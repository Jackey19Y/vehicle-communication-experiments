"""Legacy inversion and matched-control viability."""
from math import dist
from src.v2 import simulate, controls, N, PATHS, REQ, save
from src.wide import HARD, roll


def run():
    rows = []
    for theta in HARD:
        mu, G, end, t = simulate(theta, "old")
        held = simulate(theta, "old", hold=True)[2]
        ref, q = roll(theta)
        assert dist(mu, ref[:3]) < 1e-10 and abs(end-held-q) < 1e-10
        rows.append(dict(theta=theta, G=G, end=end, held=held, q=q, argmin_s=t))
    assert rows[0]["G"] > rows[1]["G"] and rows[0]["q"] < rows[1]["q"]
    power = {}
    for z, other in [(6, 6.45), (3, 3.235)]:
        power[z] = {}
        for path in PATHS:
            a, b = [simulate((x, 1.4), path)[0] for x in (z, other)]
            power[z][path] = N.cdf(10*dist(a,b)-N.inv_cdf(.95))
    result = dict(old=rows, g_req=REQ, power=power,
                  controls={p:controls(p) for p in PATHS})
    save("replay", result)
    print(result)


if __name__ == "__main__":
    run()
