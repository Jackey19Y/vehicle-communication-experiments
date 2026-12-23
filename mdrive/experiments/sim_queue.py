"""Short real SMARTS headless run. All agents are Direct kinematic chassis."""
import json
import math
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
os.environ.update(HOME=str(ROOT/".work/smarts-home"), MPLCONFIGDIR=str(ROOT/".work/mpl"),
                  PATH=str(Path(sys.executable).parent)+":"+os.environ["PATH"])
os.environ.pop("SUMO_HOME",None)

from smarts.core.smarts import SMARTS
from smarts.core.scenario import Scenario as RuntimeScenario
from smarts.core.agent_interface import AgentInterface, AgentType
from smarts.sstudio import gen_scenario
from smarts.sstudio.sstypes import Mission, Route, Scenario, TrapEntryTactic
from src.mridm import accel, effective_gap
from src.v2 import smooth

DT = .1
BRANCH = int(2/DT)
VEH = 3.68
PITCH = 12.
V = 16.


def build(directory):
    template=ROOT/"SMARTS/scenarios/sumo/straight/3lane_cruise_agents_3/map.net.xml"
    xml=template.read_text().replace("103.20","103.60").replace("96.80","96.40")
    xml=xml.replace('speed="13.89"','speed="20.00" width="3.60"')
    (directory/"map.net.xml").write_text(xml)
    starts=[(1,6+i*PITCH) for i in range(9)]
    starts.append((2,starts[-1][1]+12+VEH))
    missions=[Mission(Route(begin=("gneE3",lane,x+VEH/2),end=("gneE3",lane,"max")),
                      entry_tactic=TrapEntryTactic(start_time=0, default_entry_speed=V))
              for lane,x in starts]
    gen_scenario(Scenario(ego_missions=missions),output_dir=directory)
    interfaces={f"ego{i}":AgentInterface.from_type(AgentType.Direct,max_episode_steps=80,
                    neighborhood_vehicle_states=False,signals=False,
                    accelerometer=False,lane_positions=False)
                for i in range(len(starts))}
    plans=RuntimeScenario.discover_agent_missions(str(directory),list(interfaces))
    assert len(plans)==len(interfaces)
    scenario=RuntimeScenario(str(directory),missions=dict(zip(interfaces,plans)))
    env=SMARTS(agent_interfaces=interfaces,fixed_timestep_sec=DT,traffic_sims=[])
    return env,scenario


def shift(t,path):
    if t<=2:
        return .5*smooth(min(1., t/(1 if path=="early" else 2)))
    return .5+1.3*smooth(min(1.,(t-2)/2))


def test(env,scenario,path):
    obs=env.reset(scenario)
    ids=sorted(obs,key=lambda k:-obs[k].ego_vehicle_state.position[0])
    assert len(ids)==10
    tgap=((PITCH-VEH)*math.sqrt(1-(V/31)**4)-2)/V
    history=[]
    for tick in range(2*BRANCH+1):
        t=tick*DT
        states=[obs[k].ego_vehicle_state for k in ids]
        x=[float(e.position[0]) for e in states]
        y=[float(e.position[1]) for e in states]
        v=[float(e.speed) for e in states]
        gaps=[a-b-.5*(p.bounding_box.length+q.bounding_box.length)
              for a,b,p,q in zip(x,x[1:],states,states[1:])]
        assert min(gaps)>0 and not any(o.events.collisions or o.events.off_road for o in obs.values())
        if tick==0:
            assert abs(gaps[0]-12)<.1 and abs(y[0]-y[1]-3.6)<.05
            assert max(abs(s-V) for s in v)<.1
        history.append(dict(t=t,speeds=v,gaps=list(map(float,gaps)),side=y[0]-y[1]))
        if tick==2*BRANCH:break
        # Direct advances with the previous heading. Aim for the next segment.
        predicted=y[0]-y[1]+v[0]*DT*math.cos(float(states[0].heading))
        angle=math.asin((3.6-shift(t+2*DT,path)-predicted)/(v[0]*DT))
        yaw=math.remainder(angle-math.pi/2-float(states[0].heading),2*math.pi)/DT
        a=-1.3 if tick>=BRANCH else 0.
        commands={ids[0]:(a,yaw)}
        gap=effective_gap(gaps[0],abs(y[0]-y[1]),3.78)
        commands[ids[1]]=(accel(gap,v[1],v[0],a,T=1.3),0.)
        for i in range(2,10):
            commands[ids[i]]=(accel(gaps[i-1],v[i],v[i-1],T=tgap),0.)
        obs,_,done,_=env.step(commands)
        assert not any(done.values()), (tick,{k:obs[k].events for k,v in done.items() if v})
    assert abs(history[BRANCH]["side"]-3.1)<.03 and abs(history[-1]["side"]-1.8)<.05
    dv=[[max(0.,(a["speeds"][i]-b["speeds"][i])/DT) for i in range(2,10)]
        for a,b in zip(history,history[1:])]
    return dict(peak_decel=[max(col) for col in zip(*dv)],
                prefix_loss=sum(map(sum,dv[:BRANCH]))*DT,loss=sum(map(sum,dv))*DT,
                min_gap=min(min(r["gaps"][1:]) for r in history),
                commit_G=min(r["gaps"][0] for r in history[BRANCH:]),
                collisions=0,history=history)


def run():
    with TemporaryDirectory() as tmp:
        env,scenario=build(Path(tmp))
        try:
            out={p:test(env,scenario,p) for p in ("smooth","early")}
        finally:
            env.destroy()
    assert out["smooth"]["history"][0]==out["early"]["history"][0]
    for p,r in out.items():print(p,{k:v for k,v in r.items() if k!="history"})
    Path("results/sim_queue.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    run()
