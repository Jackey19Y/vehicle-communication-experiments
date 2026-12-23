"""Verify the paired no-F3 records and compute distances using vehicle footprints."""
import csv,sys,json
from pathlib import Path
import numpy as np
from check import shape
out=Path(sys.argv[1])
base=out.parent/'direct_20261221_161810'
seeds=(42,7,21,73,123)
def read(folder,name,part):
    with (folder/(name+'_'+part+'.csv')).open() as f:return list(csv.DictReader(f))
def frames(folder,name):
    return {(int(r['tick']),r['role']):r for r in read(folder,name,'frames')}
def background(folder,name):
    return sorted(tuple(r.values()) for r in read(folder,name,'background'))
def verify(folder,name,has):
    fs=frames(folder,name)
    roles=('F1','F2','F3') if has else ('F1','F2')
    assert len(fs)==179*(2+len(roles))
    plans=read(folder,name,'plans')
    assert len(plans)==35*len(roles)
    assert '3.05 D+E' in (folder/(name+'_events.log')).read_text()
    with np.load(folder/(name+'_raw.npz')) as raw:
        for r in plans:
            t=int(r['tick']);k=r['role']
            assert r['route_left']=='False'
            if not has:assert 'F3' not in r['ids'].split()
            p=raw[str(t)][roles.index(k)].copy()
            assert p.shape==(80,4) and np.isfinite(p).all()
            ang=np.arctan2(p[:,3],p[:,2])
            p[:,0]+=1.5*(np.cos(ang)-1)
            p[:,1]+=1.5*np.sin(ang)
            np.testing.assert_array_equal(p,json.loads(r['path']))
            ts=np.arange(1,11)/10
            v=float(fs[t,k]['v'])
            a=np.clip(2*np.sum(ts**2*(p[:10,0]-v*ts))/np.sum(ts**4),-6,2)
            x,y=p[8,:2]
            w=np.clip(2*v*y/max(4.,x*x+y*y),-.38,.38)
            assert np.allclose([a,w],[float(r['a']),float(r['omega'])],atol=1e-6)
            for i in range(t,min(t+4,178)):
                z=fs[i,k]
                if z['source']=='contact':continue
                assert z['source']=='Flow' and np.isclose(float(z['omega']),w)
                assert np.isclose(float(z['a']),np.clip(a,-20*float(z['v']),20*(20-float(z['v']))))
    return fs
def stats(fs,role):
    f=[fs[t,role] for t in range(179)]
    hit=next((r for r in f if r['contacts']),{})
    gap=min(shape(f[t]).distance(shape(fs[t,c])) for t in range(59,179) for c in 'DE')
    passed=next((f[t]['clock'] for t in range(59,179) if
        shape(f[t]).bounds[2]<min(shape(fs[t,c]).bounds[0] for c in 'DE')), '')
    lat=np.array([float(r['lateral']) for r in f])
    right=next((r['clock'] for r,d in zip(f,lat) if d < -1.65),'')
    left=next((r['clock'] for r,d in zip(f,lat) if d > 1.65),'')
    return dict(role=role,right_max_m=round(max(0.,-lat.min()),3),left_max_m=round(max(0.,lat.max()),3),
        first_right_s=right,first_left_s=left,clear_s=passed,min_DE_gap_m=round(gap,3),
        contact=hit.get('contacts',''),hit_s=hit.get('clock',''),offroad_frames=sum(int(r['offroad']) for r in f),
        end_speed_mps=round(float(f[-1]['v']),3))
def main():
    data=[]
    for seed in seeds:
        for mode,group in [('direct','B'),('midpoint','C')]:
            name=mode+('' if seed==42 else '_'+str(seed))
            orig=verify(base,name,True)
            fs=verify(out,name,False)
            assert background(base,name)==background(out,name)
            for k in ['D','E','F1','F2']:
                for t in range(179 if k in 'DE' else 41):
                    for col in ['x','y','h','v']:assert fs[t,k][col]==orig[t,k][col],(name,k,t,col)
            with np.load(base/(name+'_inputs.npz')) as a,np.load(out/(name+'_inputs.npz')) as b:
                for k in a.files:
                    if k.startswith('40_') and k!='40_neighbor_past':np.testing.assert_array_equal(a[k][:2],b[k])
                assert not np.array_equal(a['40_neighbor_past'][:2],b['40_neighbor_past'])
            for yes,fr in [(1,orig),(0,fs)]:
                for role in ('F1','F2'):
                    data.append(dict(group=group,seed=seed,F3_present=yes,**stats(fr,role)))
            print('Verified',name,'background, crash poses, initial states, network outputs and controls.')
    for mode in ('direct','midpoint'):
        re='recheck_'+mode
        assert verify(out,re,True)==frames(base,mode)
        with np.load(out/(re+'_raw.npz')) as a,np.load(base/(mode+'_raw.npz')) as b:
            for k in b.files:np.testing.assert_array_equal(a[k],b[k])
    with (out/'paired_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
    print('Verified both seed 42 reruns and 10 matched pairs. 700 new no-F3 trajectories and 210 baseline rerun trajectories.')
if __name__=='__main__':main()
