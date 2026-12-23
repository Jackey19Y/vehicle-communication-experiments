import csv,sys
from pathlib import Path
out=Path(sys.argv[1])
def read(name):
    with (out/(name+'.csv')).open() as h:return list(csv.DictReader(h))
fs,ac,ps,bg=map(read,['frames','actions','packets','background'])
def select(rows,k):return [r for r in rows if r['case']==k]
def same(rows,k,l):
    def data(c):return sorted(tuple(v for x,v in r.items() if x!='case') for r in select(rows,c))
    assert data(k)==data(l),(k,l)
for k,l in [('off','outage'),('one','late'),('relay','relay_repeat')]:
    for rows in (fs,ac,bg):same(rows,k,l)
same(ps,'relay','relay_repeat')
same(bg,'one','relay')
for a,b in zip(select(fs,'one'),select(fs,'relay')):
    assert all(a[x]==b[x] for x in a if x.startswith(('A_','B_')))
same([r for r in ac if r['role']!='C'],'one','relay')
assert not any(r['id'].split('-')[-1] in ('1645','1670','1678') for r in bg)
assert all(r['lead']==dict(A='',B='ego0',C='ego1')[r['role']] for r in ac)
res=[]
for k in ['off','one','relay','outage','late','relay_repeat']:
    f=select(fs,k)
    assert len(f)==101 and not any(x['events'] for x in f)
    row=dict(case=k)
    for r in 'ABC':
        v=[float(x[r+'_v']) for x in f]
        assert min(v)>=0 and v[-1]==0
        t=next(i for i in range(1,100) if v[i-1]-v[i]>=.1 and v[i]-v[i+1]>=.1)
        row[r+'_onset_s']=t/20
        row[r+'_delay_s']=round(t/20-row['A_onset_s'],3)
    for p in ('AB','BC'):row[p+'_min_m']=round(min(float(x[p]) for x in f),4)
    row['attempts']=len(select(ps,k))
    print(row)
    res.append(row)
with (out/'summary.csv').open('w') as h:
    w=csv.DictWriter(h,fieldnames=res[0]);w.writeheader();w.writerows(res)
print('background range',min(int(x['bg']) for x in fs),max(int(x['bg']) for x in fs))
