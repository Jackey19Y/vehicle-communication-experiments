"""Continuous feedback. First-axis strips and cumulative-displacement boxes."""
from src.v3 import points, row, grid, kernel, save, certify, REQ, matrix, output, unpack
from src.v3_abort import retreat

N=8
M=8


def batch(lib, name, rows, size):
    out=output(size*len(rows))
    getattr(lib,name)(len(rows),matrix(rows),out)
    return unpack(out,size)


def run():
    gammas=[i/10 for i in range(90,121)]+[REQ]
    margins=retreat()
    print("abort",margins)
    drivers=[(z/100,t) for z in range(300,511,2) for t in (1.3,1.5)]
    with kernel("src/v3_action.cpp") as lib:
        boxes=grid(lib)[0]
        refs=points(lib,[row(0,d) for d in drivers])
        lines=[]
        for k in range(N):
            a,b=k/(2*N),(k+1)/(2*N)
            # Propose pairs at both extreme continuations, then certify jointly.
            lo,hi=[points(lib,[(1,*d,(a+b)/2,s) for d in drivers]) for s in (0,.5)]
            trial=set()
            for gamma in gammas:
                for src in (refs,hi):
                    for idx in (0,1):
                        i=next((i for i in range(idx,len(src),2) if src[i][3]<gamma-.045),None)
                        if i is None: continue
                        for joff in (0,1):
                            js=[j for j in range(joff,len(src),2)
                                if abs(hi[i][4]-hi[j][4])<.35 and
                                sum((hi[i][r]-hi[j][r])**2 for r in (4,6,8))<.286**2]
                            if js: trial.add((drivers[i],drivers[js[0]]))
            for z in (5.55,5.7,5.8,5.9,6.):
                for highT in (1.3,1.5):
                    for lowT in (1.3,1.5):
                        trial.add(((6.9,lowT),(z,highT)))
            trial=sorted(trial)
            jobs=[(a,b,m/(2*M),(m+1)/(2*M),*x,*y) for x,y in trial for m in range(M)]
            res=batch(lib,"joint",jobs,4)
            valid=[]
            ref=points(lib,[row(0,d) for pair in trial for d in pair])
            for j,(x,y) in enumerate(trial):
                vals=res[j*M:(j+1)*M]
                D=max(v[0] for v in vals)
                if D>=2.92640: continue
                valid.append(dict(pair=[x,y],D=D,lo=max(v[2] for v in vals),
                    hi=min(v[3] for v in vals),gap=min(v[1] for v in vals),
                    reflo=ref[2*j][3],refhi=ref[2*j+1][2]))
            def top(fn):
                best=max(valid,key=fn)
                return [max(0.,fn(best)-1e-8),best if fn(best)>0 else None]
            def gate(g,prefix):
                return top(lambda v:v[prefix+"hi"]-g if v[prefix+"lo"]<g-1e-8 else 0)
            lines.append(dict(first=[a,b],all=top(lambda v:v["gap"]),
                              reference=top(lambda v:v["refhi"]-v["reflo"]),
                              gates=[[gate(g,""),gate(g,"ref")] for g in gammas]))
    scan=[]
    for i,g in enumerate(gammas):
        scan.append(dict(gamma=g,smooth_ub=certify(boxes,gamma=g)["gate"],
                         actual_lb=min(l["gates"][i][0][0] for l in lines),
                         ref_lb=min(l["gates"][i][1][0] for l in lines)))
    summary=dict(all_lb=min(l["all"][0] for l in lines),reference_lb=min(l["reference"][0] for l in lines))
    print(summary,scan[-1])
    save("continuous",dict(scan=scan,strips=lines,second_boxes=M,retreat=margins,**summary))


if __name__=="__main__":
    run()
