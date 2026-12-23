"""SMARTS Direct closed loop on the existing incident with a 2-second measured history."""
from pathlib import Path
from contextlib import ExitStack, closing
import sys
import csv
import json
import time
from datetime import datetime
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from runner import (gym, AgentInterface, AgentType, gen_scenario, Scenario, Mission, Route,
                    TrapEntryTactic, describe)
from smarts.core.agent_interface import DoneCriteria
from policy import Driver, Leader, visible
from network import Network
from geometry import brake

# Positions refer to the old 200 m straight at tick zero.
FLEET = dict(A=(1,63.36,18), B=(1,41.68,18), C=(1,26.,18),
             D=(1,123.60,0), E=(1,115,5), L=(2,58,13), R=(0,72,13))
SCENE = HERE/'scene'
SEED = 42

def build():
    SCENE.mkdir(exist_ok=True)
    xml = (HERE.parent/'scenario/map.net.xml').read_text()
    (SCENE/'map.net.xml').write_text(xml.replace('200.00','240.00'))
    missions = [Mission(Route(begin=('gneE3',lane,x+40-2*v+1.84),end=('gneE3',lane,'max')),
                        entry_tactic=TrapEntryTactic(start_time=0,default_entry_speed=float(v)))
                for lane,x,v in FLEET.values()]
    gen_scenario(Scenario(ego_missions=missions),output_dir=SCENE)

def start(stack):
    api = {r:AgentInterface.from_type(AgentType.Direct,done_criteria=DoneCriteria(collision=False))
           for r in FLEET}
    env=stack.enter_context(closing(gym.make('smarts.env:hiway-v1',scenarios=[str(SCENE)],agent_interfaces=api,
        fixed_timestep_sec=.05,headless=True,seed=SEED,observation_options='unformatted',
        action_options='unformatted',disable_env_checker=True)))
    obs,_=env.reset(seed=SEED)
    ids={r:min(obs,key=lambda k:abs(obs[k].ego_vehicle_state.position[0]-(x+40-2*v)))
         for r,(_,x,v) in FLEET.items()}
    assert len(set(ids.values()))==7
    return env,obs,ids

def tracking(path,v):
    # Least-squares constant acceleration for the first second of the model's longitudinal path.
    times=[i/10 for i in range(1,11)]
    estimate=2*sum(t*t*(p[0]-t*v) for t,p in zip(times,path))/sum(t**4 for t in times)
    return max(-6., min(2.,estimate))

def trial(name,case,model,output):
    from adapter import plan
    print('starting',name,flush=True)
    with ExitStack() as stack:
        env,obs,ids=start(stack)
        roles={obs[k].ego_vehicle_state.id:r for r,k in ids.items()}
        info=describe(env)
        info.update(ids=ids)
        print(info,flush=True)
        drivers=dict(A=Leader(True),B=Driver(),C=Driver())
        net=Network(case,SEED,stack)
        frozen=set()
        history,frames,actions,plans=[],[],[],[]
        control=0.
        for i in range(-40,141):
            es={r:obs[k].ego_vehicle_state for r,k in ids.items()}
            row=dict(tick=i,time_s=i/20)
            contacts=set()
            for r,e in es.items():
                lane,x,v=FLEET[r]
                row[r+'_x']=float(e.position[0])-40
                row[r+'_v']=float(e.speed)
                if i==0:assert abs(row[r+'_x']-x)<.01 and abs(e.speed-v)<.01,(r,e.position,e.speed)
                assert e.lane_index==lane and not obs[ids[r]].events.off_road and e.speed>=-1e-7
                for c in obs[ids[r]].events.collisions:
                    pair=''.join(sorted([r,roles[c.collidee_id]]))
                    contacts.add(pair)
                    frozen.update(pair)
            row['contacts']=' '.join(sorted(contacts))
            row['BC']=row['B_x']-row['C_x']-(es['C'].bounding_box.length+es['B'].bounding_box.length)/2
            frames.append(row)
            if i==140:break
            if i%2==0 and 'C' not in frozen:
                c=es['C']
                b=next(n for n in obs[ids['C']].neighborhood_vehicle_states if n.id==es['B'].id)
                assert b.lane_id==c.lane_id
                history.append(tuple(map(float,(c.position[0],c.speed,b.position[0],b.speed,
                                               b.bounding_box.width,b.bounding_box.length))))
            a={r:0. for r in FLEET}
            label='warmup'
            if i>=0:
                front=visible(obs[ids['A']],es['E'].id)
                if front and front[1]<.1 and drivers['A'].due is None:
                    drivers['A'].schedule(i,'stopped_vehicle')
                seq=drivers['A'].sample(i,net.samples)
                if seq is not None:net.send(0,i,seq,i)
                inbox=net.deliver(i)
                for r,d in drivers.items():
                    lead=None if r=='A' else visible(obs[ids[r]],es[{'B':'A','C':'B'}[r]].id,hide_others=r=='C')
                    if r=='C' and model is not None:
                        # The checkpoint has no V2V input. Only the separate alert override sees the inbox.
                        d.act(i,es[r].speed,None,inbox[r])
                        if r in frozen:
                            label='contact'
                        elif d.started is not None:
                            label='V2V'
                            a[r]=brake(es[r].speed)
                        else:
                            label='Flow'
                            v=float(es[r].speed)
                            if i%2==0:
                                assert len(history)>=21
                                before=time.perf_counter()
                                path=plan(model,float(es[r].position[0]),v,history,SEED+i//2)
                                latency=(time.perf_counter()-before)*1000
                                control=tracking(path,v)
                                plans.append(dict(tick=i,seed=SEED+i//2,ms=latency,x1=path[9][0],y1=path[9][1],
                                                  target=control,path=json.dumps(path)))
                            a[r]=max(-v*20,min(control,(20-v)*20))
                    else:
                        (a[r],_),_=d.act(i,es[r].speed,lead,inbox[r])
                        if r=='C':label='rule'
                    if d.started==i and d.packet:d.packet['used_tick']=i
            for r in frozen:
                a[r]=-float(es[r].speed)*20
            if 'C' in frozen:label='contact'
            actions.append(dict(tick=i,C_source=label,**a))
            obs,_,done,trunc,_=env.step({ids[r]:(acc,0.) for r,acc in a.items()})
            assert not any(done.values()) and not any(trunc.values())
        for file,rows in [('frames',frames),('actions',actions),('plans',plans),('packets',net.log)]:
            if rows:save(output/(name+'_'+file+'.csv'),rows)
        assert any('DE' in f['contacts'] for f in frames)
        first=next((f['time_s'] for f in frames if 'BC' in f['contacts']),None)
        result=dict(trial=name,BC_contact_s=first,BC_min_m=round(max(0,min(f['BC'] for f in frames)),3),
                    C_final_v=round(frames[-1]['C_v'],3),C_v_at_incident=round(frames[60]['C_v'],3),
                    V2V_tick=next((p['used_tick'] for p in net.log if p['link']=='B-C' and p['used_tick'] is not None),None),
                    plans=len(plans),median_ms=round(median(p['ms'] for p in plans),2) if plans else None)
        print(result,flush=True)
        return result,frames,actions,info

def save(path,rows):
    with path.open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def main():
    from adapter import load
    out=HERE.parents[1]/'results_flow'/datetime.now().strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True)
    print(out,flush=True)
    build()
    model=load()
    runs={}
    for kind,case in [('rule','one'),('rule','relay'),('flow','one'),('flow','relay'),('flow','off'),('flow','one_repeat')]:
        key=kind+'_'+case
        runs[key]=trial(key,case.split('_')[0],model if kind=='flow' else None,out)
        save(out/'summary.csv',[r[0] for r in runs.values()])
        (out/'backend.json').write_text(json.dumps({k:v[3] for k,v in runs.items()},indent=2))
    for prefix in ('flow','rule'):
        lhs,rhs=(runs[prefix+'_'+case] for case in ('one','relay'))
        for a,b in zip(lhs[1],rhs[1]):
            if 'BC' in a['contacts'] or 'BC' in b['contacts']:break
            assert all(a[r+'_'+q]==b[r+'_'+q] for r in 'ABDELR' for q in 'xv')
    assert runs['flow_one'][1:3]==runs['flow_one_repeat'][1:3]
    assert runs['flow_one'][2][:68]==runs['flow_relay'][2][:68]
    print('PASS: replay, A/B isolation, identical control until external override',flush=True)

if __name__=='__main__':main()
