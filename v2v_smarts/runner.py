"""SMARTS-only dynamics. All measurements come from the returned observations."""
import sys
from pathlib import Path
from contextlib import closing

import gymnasium as gym
import smarts
from geometry import DT, LANE, brake, bind, measure
from smarts.core.agent_interface import AgentInterface, AgentType
from smarts.sstudio import gen_scenario
from smarts.sstudio.sstypes import Mission, Route, Scenario, TrapEntryTactic

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def build_scene(starts, directory="scenario"):
    source = ROOT / "SMARTS/scenarios/sumo/straight/3lane_cruise_agents_3/map.net.xml"
    scene = HERE / directory
    scene.mkdir(exist_ok=True)
    old = 'id="gneE3_1" index="1" speed="13.89"'
    xml = source.read_text()
    if xml.count(old) != 1:
        raise ValueError("unexpected input map")
    (scene / "map.net.xml").write_text(xml.replace(old, old.replace("13.89", "20.00")))
    missions = [Mission(Route(begin=("gneE3", 1, x), end=("gneE3", 1, "max")),
                        entry_tactic=TrapEntryTactic(start_time=0, default_entry_speed=18.0))
                for x in starts]
    gen_scenario(Scenario(ego_missions=missions), output_dir=scene)
    return scene


def environment(scene, count, seed):
    interfaces = {f"ego{i}": AgentInterface.from_type(AgentType.Direct, max_episode_steps=200)
                  for i in range(count)}
    return gym.make("smarts.env:hiway-v1", scenarios=[str(scene)], headless=True,
                    agent_interfaces=interfaces, fixed_timestep_sec=DT, seed=seed,
                    observation_options="unformatted", action_options="unformatted",
                    disable_env_checker=True)


def describe(env):
    sim = env.unwrapped.smarts
    traci = [p._traci_conn for p in sim.traffic_sims if type(p).__name__ == "SumoTrafficSimulation"]
    return dict(chassis=[type(v.chassis).__name__ for v in sim.vehicle_index.vehicles],
                sumo_process=any(c and c.connected and c.viable for c in traci),
                sumo_version=[c.getVersion() for c in traci if c and c.connected],
                providers=[type(p).__name__ for p in sim.providers],
                traffic=[type(p).__name__ for p in sim.traffic_sims],
                road_map=type(sim.scenario.road_map).__name__)



LENGTH = 3.68  # single-vehicle measurement, mission offset is at front bumper
STARTS = [20 + LENGTH/2 + i*(18+LENGTH) for i in range(3)]

def probe(starts, single):
    scene = build_scene(starts, "probe" if single else "scenario")
    with closing(environment(scene, len(starts), 42)) as env:
        obs, _ = env.reset(seed=42)
        print(describe(env))
        roles = bind(obs)
        for t in range(141):
            assert len(obs) == len(starts), obs.keys()
            if not single:
                row, issues = measure(obs, roles, t)
                assert not issues and all(abs(row[p+"_gap_m"]-18)<.01 for p in ("AB","BC")), row
            acts = {}
            for k, o in obs.items():
                e = o.ego_vehicle_state
                a = brake(e.speed) if single and t >= 20 else 0.
                print(t, o.elapsed_sim_time, k, e.id, e.lane_id, *e.position[:2],
                      e.bounding_box.length, e.speed, a, [n.id for n in o.neighborhood_vehicle_states])
                assert e.speed >= -1e-10 and e.lane_id == LANE and not o.events.collisions
                if single:
                    assert abs(e.speed - max(0, 18-.3*max(0,t-20)))<1e-8
                if not single or t <= 20:
                    assert abs(e.speed-18.) < .01
                if single and t >= 81:
                    assert abs(e.speed) < 1e-8
                acts[k] = (a, 0.)
            if t < 140:
                obs, _, done, trunc, _ = env.step(acts)
                assert not any(done.values()) and not any(trunc.values()), done



def closed_loop(scene, seed, cruise, net, frames, actions, meta):
    from policy import Leader, Driver, visible

    drivers = dict(A=Leader(cruise), B=Driver(), C=Driver())
    with closing(environment(scene, 3, seed)) as env:
        obs, _ = env.reset(seed=seed)
        roles = bind(obs)
        meta.update(describe(env), roles=roles)
        ids = {r: obs[k].ego_vehicle_state.id for r,k in roles.items()}
        done = trunc = {}
        for t in range(141):
            row, errors = measure(obs, roles, t)
            frames.append(row)
            if any(done.values()) or any(trunc.values()):
                errors.append(f"early termination {done} {trunc}")
            if errors:
                raise RuntimeError(", ".join(errors))
            for r in roles:
                if abs(row[r+"_sim_s"]-frames[0][r+"_sim_s"]-t*DT)>1e-6:
                    raise RuntimeError("clock drift")
                if t and row[r+"_x_m"] < frames[-2][r+"_x_m"]-1e-8:
                    raise RuntimeError("reversing")
            if t == 140:
                break
            leads = dict(A=None, B=visible(obs[roles["B"]], ids["A"]),
                         C=visible(obs[roles["C"]], ids["B"], hide_others=True))
            if not leads["B"] or not leads["C"]:
                raise RuntimeError("missing predecessor")
            inbox = {r: [] for r in roles}
            if net is not None:
                seq = drivers["A"].sample(t, net.samples)
                if seq is not None:
                    net.send(0, t, seq, t)
                inbox = net.deliver(t)
            acts = {}
            for r, k in roles.items():
                d, lead = drivers[r], leads[r]
                acts[k], acc = d.act(t, row[r+"_v_mps"], lead, inbox[r])
                p = d.packet if d.started == t else None
                if p:
                    p["used_tick"] = t
                actions.append(dict(tick=t, time_s=t/20, role=r, agent=k,
                                    lead_id=lead[0] if lead else "", lead_v=lead[1] if lead else None,
                                    lead_acc=acc, inbox=" ".join(str(m["seq"]) for m in inbox[r]),
                                    confirm_tick=d.confirm, due_tick=d.due, source=d.source,
                                    first_command=int(d.started==t), a_mps2=acts[k][0], yaw_rad_s=acts[k][1],
                                    origin=p["origin"] if p else "", seq=p["seq"] if p else None,
                                    sample_tick=p["sample_tick"] if p else None))
            obs, _, done, trunc, _ = env.step(acts)
    return drivers


def local_probe():
    frames, actions, meta = [], [], {}
    drivers = closed_loop(build_scene(STARTS), 42, False, None, frames, actions, meta)
    print(meta)
    for row in frames:
        print(row["tick"], *(row[r+"_v_mps"] for r in "ABC"), row["AB_gap_m"], row["BC_gap_m"])
    for r, d in drivers.items():
        print(r, d.confirm, d.started, d.source)
        assert d.started is not None and frames[-1][r+"_v_mps"] < 1e-8

if __name__ == "__main__":
    print(sys.executable, sys.version, smarts.__file__)
    if "--single" in sys.argv:
        probe([20.], True)
    elif "--cruise" in sys.argv:
        probe(STARTS, False)
    elif "--local" in sys.argv:
        local_probe()
