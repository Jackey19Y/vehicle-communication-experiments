"""Longitudinal measurements for the +x, 200 m straight."""
from math import isfinite

DT = .05
LANE = "gneE3_1"


def brake(speed):
    return -min(6., max(0., float(speed)) / DT)


def bind(obs):
    return dict(zip("ABC", sorted(obs, key=lambda k: -obs[k].ego_vehicle_state.position[0])))


def measure(obs, roles, tick):
    data = dict(tick=tick, time_s=tick/20)
    issues = []
    for r, k in roles.items():
        if k not in obs:
            issues.append(r + ":missing")
            continue
        o = obs[k]
        e = o.ego_vehicle_state
        v = dict(agent=k, vehicle=e.id, sim_s=o.elapsed_sim_time, lane=e.lane_id,
                 x_m=float(e.position[0]), y_m=float(e.position[1]),
                 length_m=float(e.bounding_box.length), v_mps=float(e.speed),
                 collisions=len(o.events.collisions), events=str(o.events))
        data.update({r+"_"+key: val for key, val in v.items()})
        if o.events.collisions:
            issues.append(r+":collision")
        if e.lane_id != LANE or o.events.off_road or o.events.off_route or o.events.on_shoulder:
            issues.append(r+":off_lane")
        if e.speed < -1e-9 or not all(isfinite(v[q]) for q in ("x_m","y_m","length_m","v_mps")):
            issues.append(r+":invalid_motion")
        if not tick and abs(e.speed-18) > .2:
            issues.append(r+":initial_speed")
    for a, b in ("AB", "BC"):
        if a+"_x_m" in data and b+"_x_m" in data:
            gap = data[a+"_x_m"]-data[b+"_x_m"]-(data[a+"_length_m"]+data[b+"_length_m"])/2
            data[a+b+"_gap_m"] = gap
            if gap < 0 or (not tick and abs(gap-18) > .3):
                issues.append(a+b+":gap")
    if len(obs) != 3:
        issues.append("vehicle_count")
    if not tick and abs(data.get("C_x_m", -100)-20) > .3:
        issues.append("C:initial_x")
    return data, issues
