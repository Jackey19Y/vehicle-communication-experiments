"""Extract one real three-vehicle clip or read the tiny included extract.
Source CC BY-SA 4.0, Geiger & Straehle (2021). See DATA.md, no counterfactual labels.
"""
import csv,math,sys,json
from pathlib import Path

def extract():
    import xml.etree.ElementTree as ET
    from bisect import bisect_left
    m=Path('../data/hee.kml')
    tree=ET.parse(m)
    line=next(p for p in tree.findall('.//{*}Placemark') if p.find('{*}name').text=='Dashed Line 1/2')
    xy=[s.split(',') for s in line.find('.//{*}coordinates').text.split()]
    centers=sorted(((13.523-float(a))*70100,float(b)) for a,b,*_ in xy)
    def edge(s):
        i=bisect_left(centers,(s,-float('inf')))
        (x1,y1),(x2,y2)=centers[i-1],centers[i]
        assert x1<=s<=x2
        return y1+(y2-y1)*(s-x1)/(x2-x1)
    rows=[]
    with Path('../data/hee.csv').open() as f:
        rd=csv.DictReader(f,delimiter='\t')
        for idx,r in enumerate(rd):
            if idx>=39000: break
            frame,vehicle=int(r['frameid']),int(r['objectid'])
            if r['videoid']!='2' or not 1506<=frame<=1606 or vehicle not in (50,54,56):continue
            s=(13.523-float(r['longitude']))*70100
            d=(float(r['latitude'])-edge(s))*111250-3.75
            rows.append([vehicle,frame,round(s,5),round(d,5),float(r['speed'])])
    assert len(rows)==303
    with Path('results/hee_short.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['object','frame','s_m','edge_proxy_m','speed_source'])
        writer.writerows(rows)

def run():
    if '--extract' in sys.argv:extract()
    with Path('results/hee_short.csv').open() as f:
        d={(int(r['object']),int(r['frame'])):list(map(float,[r['s_m'],r['edge_proxy_m'],r['speed_source']]))
           for r in csv.DictReader(f)}
    assert len(d)==303
    summary={}
    for k in [50,54,56]:
        prev=d[k,1506];last=d[k,1606]
        implied=(last[0]-prev[0])/4.
        mean=sum(d[k,t][2]/3.6 for t in range(1506,1607))/101
        summary[k]=dict(approx_x_speed_mps=implied,mean_speed_div3_6=mean,
                        endpoint_speed_change_mps=(last[2]-prev[2])/3.6,
                        last_two_seconds_change_mps=(last[2]-d[k,1556][2])/3.6,
                        proxy_at_1556=d[k,1556][1],proxy_at_1606=last[1])
        assert abs(implied-mean)<.3
    summary['center_offsets_1556_m']={k:d[k,1556][0]-d[54,1556][0] for k in [50,56]}
    print(json.dumps(summary,indent=2))
    Path('results/hee.json').write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':run()
