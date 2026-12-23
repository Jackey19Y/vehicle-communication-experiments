from runner import ROOT,HERE,describe,gym,AgentInterface,AgentType,gen_scenario,Scenario,Mission,Route,TrapEntryTactic
from smarts.core.agent_interface import DoneCriteria
from contextlib import ExitStack,closing
from policy import Driver,Leader,visible
from network import Network
from datetime import datetime
import csv,json

out=ROOT/'results_incident'/datetime.now().strftime('%Y%m%d_%H%M%S')
if __name__=="__main__":out.mkdir(parents=True)
if __name__=="__main__":print(out)
def save(name,rows):
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
def trial(gap,key):
    specs=dict(A=(1,63.36,18),B=(1,41.68,18),C=(1,38-gap,18),
               D=(1,123.60,0),E=(1,115,5),L=(2,58,13),R=(0,72,13))
    scene=HERE/f'incident_{gap}'
    scene.mkdir(exist_ok=True)
    (scene/'map.net.xml').write_bytes((HERE/'scenario/map.net.xml').read_bytes())
    missions=[Mission(Route(begin=('gneE3',lane,x+1.84),end=('gneE3',lane,'max')),
                      entry_tactic=TrapEntryTactic(start_time=0,default_entry_speed=float(v)))
              for lane,x,v in specs.values()]
    gen_scenario(Scenario(ego_missions=missions),output_dir=scene)
    api={k:AgentInterface.from_type(AgentType.Direct,done_criteria=DoneCriteria(collision=False)) for k in specs}
    with ExitStack() as stack:
        env=stack.enter_context(closing(gym.make('smarts.env:hiway-v1',scenarios=[str(scene)],agent_interfaces=api,
                fixed_timestep_sec=.05,headless=True,seed=42,observation_options='unformatted',action_options='unformatted',disable_env_checker=True)))
        obs,_=env.reset(seed=42)
        ids={r:min(obs,key=lambda k:abs(obs[k].ego_vehicle_state.position[0]-x)) for r,(_,x,v) in specs.items()}
        assert len(set(ids.values()))==7
        print(gap,key,ids,describe(env))
        roles={obs[k].ego_vehicle_state.id:r for r,k in ids.items()}
        ds=dict(A=Leader(True),B=Driver(),C=Driver())
        net=Network(key,42,stack)
        frozen=set();hits={};frames=[]
        for i in range(141):
            es={r:obs[k].ego_vehicle_state for r,k in ids.items()}
            row=dict(gap=gap,case=key,tick=i,time=i/20)
            contacts=set()
            for r,e in es.items():
                o=obs[ids[r]]
                lane,x,v=specs[r]
                row[r+'_x']=float(e.position[0]);row[r+'_v']=float(e.speed)
                if i==0:assert abs(e.position[0]-x)<.01 and abs(e.speed-v)<.01,(r,e.position,e.speed)
                assert e.lane_index==lane and not o.events.off_road and e.speed>=-1e-8
                for c in o.events.collisions:
                    pair=''.join(sorted([r,roles[c.collidee_id]]))
                    contacts.add(pair);hits.setdefault(pair,i)
                    frozen.update(pair)
            row['contacts']=' '.join(sorted(contacts))
            for a,b in ('DE','EA','AB','BC'):
                row[a+b]=row[a+'_x']-row[b+'_x']-(es[a].bounding_box.length+es[b].bounding_box.length)/2
            frames.append(row)
            if i==140:break
            front=visible(obs[ids['A']],es['E'].id)
            if front and front[1]<.1 and ds['A'].due is None:
                ds['A'].schedule(i,'stopped_vehicle')
            seq=ds['A'].sample(i,net.samples)
            if seq is not None:net.send(0,i,seq,i)
            inbox=net.deliver(i)
            actions={}
            for r,k in ids.items():
                a=(0.,0.)
                if r in ds:
                    d=ds[r]
                    lead=None if r=='A' else visible(obs[k],es[{'B':'A','C':'B'}[r]].id,hide_others=r=='C')
                    a,_=d.act(i,es[r].speed,lead,inbox[r])
                    if d.started==i and d.packet:d.packet['used_tick']=i
                actions[k]=(-es[r].speed*20,0.) if r in frozen else a
                acts.append(dict(gap=gap,case=key,tick=i,role=r,agent=k,mode='hold_zero' if r in frozen else 'acceleration',value=actions[k][0]))
            obs,_,done,trunc,_=env.step(actions)
            assert not any(done.values()) and not any(trunc.values())
        allframes.extend(frames)
        logs.extend(dict(gap=gap,case=key,**p) for p in net.log)
        print('events',hits,[(r,d.started) for r,d in ds.items()],frames[-1])
        assert set(hits) in ({'DE'},{'DE','BC'}) and all(frames[-1][r+'_x']>128 for r in 'LR')
        def onset(r):
            v=[f[r+'_v'] for f in frames]
            return next(i for i in range(1,140) if v[i-1]-v[i]>=.1 and v[i]-v[i+1]>=.1)
        summary.append(dict(gap=gap,case=key,incident_s=hits['DE']/20,A_cmd=ds['A'].started/20,
             C_delay=(onset('C')-onset('A'))/20,BC_contact_s=hits['BC']/20 if 'BC' in hits else '',
             BC_min=round(max(0,min(f['BC'] for f in frames)),3),left_pass=True,right_pass=True))
        return frames
if __name__=="__main__":
    allframes=[];logs=[];acts=[];summary=[]
    for gap in (18,12):
        cases={}
        for k in ['off','one','relay']:
            cases[k]=trial(gap,k)
            for name,rows in [('frames',allframes),('actions',acts),('packets',logs),('summary',summary)]:
                if rows:save(name,rows)
        for a,b in zip(cases['one'],cases['relay']):
            if 'BC' in a['contacts']:break
            assert all(a[r+'_'+q]==b[r+'_'+q] for r in 'ABDELR' for q in 'xv')
    print(summary)
