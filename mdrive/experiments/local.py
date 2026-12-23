"""Nine development neighbors. Counts have no statistical population interpretation."""
import csv
from pathlib import Path
from experiments.witness import example

def run():
    out=[]
    for g in [33.,35.,37.]:
        for v in [10.5,11.,11.5]:
            r=example(lead_gap=g,lead_speed=v)
            A,B=r['by_zeta'][3],r['by_zeta'][7]
            shortA,shortB=A['extra_shortfall_m'],B['extra_shortfall_m']
            bound=A['margin_mps2']>0
            labels=shortA>=.25 and shortB<=.10
            out.append(dict(gap=g,speed=v,prefix_discrepancy=r['max_prefix_diff'],
                            dominance_slack=A['margin_mps2'],all_bounded_inputs=int(bound),
                            q3=shortA,q7=shortB,contrast=shortA-shortB,opposite_classes=int(labels),
                            witnessed_blind_pair=int(bound and labels)))
    with Path('results/local.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=out[0].keys())
        wr.writeheader();wr.writerows(out)
    print(len(out),'observed match',sum(r['prefix_discrepancy']==0 for r in out))
    print({k:sum(r[k] for r in out) for k in ['all_bounded_inputs','opposite_classes','witnessed_blind_pair']})
if __name__=='__main__':run()
