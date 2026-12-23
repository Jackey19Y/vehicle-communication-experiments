"""Scalar cross-check using the original visual angle formula in mridm."""
from math import dist
from src.mridm import accel, effective_gap

CENTER = (.35, 0., 0.)
HARD = ((3.615, 1.3), (4.324, 1.5))


def roll(theta, path=CENTER, *, press_z=None):
    z, T = theta
    d, c1, c2 = path

    def step(x, v, i, press=False):
        t = i / 20
        r = max(0., t - 2)
        if i < 40:
            u = (i % 20) / 20
            c = c1 if i < 20 else c2
            f = u*u*(3-2*u) + 16*c*u*u*(1-u)**2
            y = 3.6 - (d*f if i < 20 else d+(.7-d)*f)
            a, b = 0., 0.
        else:
            u = r / 2
            y = 2.9 - (1.1*u*u*(3-2*u) if press else 0.)
            a, b = -1.3, 1.6
        gain = press_z if press_z is not None and press and y < 2.9 else z
        g = effective_gap(12+16*t+a*r*r/2-x, y, gain)
        dv = min(accel(g, v, 16+a*r, a, T=T),
                 accel(65+16*t+b*r*r/2-x, v, 16+b*r, b, T=T))
        vn = v + dv/20
        return x+(v+vn)/40, vn

    state = (0., 16.)
    mu = []
    for i in range(40):
        state = step(*state, i)
        if i % 10 == 9:
            mu.append(state[1])

    def end(press):
        s = state
        for i in range(40, 80):
            s = step(*s, i, press)
        return s[0]

    return mu, end(False) - end(True)


def contrast(drivers, path=CENTER):
    (a, low), (b, high) = (roll(theta, path) for theta in drivers)
    return dist(a, b)*10, high-low
