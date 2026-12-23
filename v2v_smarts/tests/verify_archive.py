"""Independent post-run cross-check from the exported files, with no simulator imports."""
import csv
import json
import struct
import sys
from pathlib import Path

out = Path(sys.argv[1])
config = json.loads((out/"config.json").read_text())


def rows(name):
    with (out/(name+".csv")).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


trials = rows("trials")
frames = {(f["trial"],int(f["tick"])):f for f in rows("trajectories")}
acts = {(a["trial"],a["role"],int(a["tick"])):a for a in rows("actions")}
packets = rows("packets")
assert len(trials)==49 and all(not x["failure"] for x in trials)
assert len(frames)==49*141 and len(acts)==49*140*3
assert all(r["sumo_process"] for r in config["runs"].values())
used = set()
for p in packets:
    h = 1 if p["link"]=="A-B" else 2
    assert p["link"] in ("A-B","B-C")
    assert struct.unpack("!BBBHIB",bytes.fromhex(p["raw_hex"])) == (1,1,0,int(p["seq"]),int(p["sample_tick"]),h)
    if p["status"]=="lost":
        assert not p["received_tick"] and not p["used_tick"]
        continue
    assert int(p["send_tick"])+int(p["delay_tick"])==int(p["received_tick"])
    assert int(p["age_ms"])==50*(int(p["received_tick"])-int(p["sample_tick"]))
    if p["used_tick"]:
        key = (p["trial"],p["link"][-1],int(p["used_tick"]))
        assert p["status"]=="accepted" and int(p["age_ms"])<=300
        assert key[-1] == int(p["received_tick"])+5
        a = acts[key]
        assert a["first_command"]=="1" and all(a[c]==p[c] for c in ("origin","seq","sample_tick"))
        assert key not in used
        used.add(key)
assert used=={k for k,a in acts.items() if a["first_command"]=="1" and a["source"]=="V2V"}
for t in trials:
    uid = t["trial"]
    for r in "ABC":
        speeds = [float(frames[uid,i][r+"_v_mps"]) for i in range(141)]
        assert min(speeds)>=0
        found = next((i for i in range(1,140)
                      if speeds[i-1]-speeds[i]>=.1 and speeds[i]-speeds[i+1]>=.1),None)
        assert str(found or "")==t[r+"_onset_tick"]
        if found:
            assert acts[uid,r,found-1]["first_command"]=="1" and speeds[-1]==0
        for i in range(140):
            a = acts[uid,r,i]
            if r=="C":
                assert a["lead_id"]==frames[uid,i]["B_vehicle"]
            assert abs(speeds[i+1]-speeds[i]-.05*float(a["a_mps2"]))<1e-8
print("Verified",len(trials),"trials,",len(frames),"frames,",len(acts),"actions,",
      len(packets),"attempts,",len(used),"used alerts")
if len(sys.argv)>2:
    for file in sorted(out.glob("*.csv")):
        assert file.read_bytes()==(Path(sys.argv[2])/file.name).read_bytes(),file
        print("Identical:",file.name)
