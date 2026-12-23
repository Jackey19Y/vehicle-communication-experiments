"""Exercise the nuPlan reader on an in-memory-size SQL fixture, or one real mini log."""
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from src.nuplan_log import candidates, mini_logs, read_log, screen


def fixture(path):
    start = 2_000_000
    db = sqlite3.connect(path)
    db.executescript("""
    CREATE TABLE category(token BLOB PRIMARY KEY, name TEXT);
    CREATE TABLE track(token BLOB PRIMARY KEY, category_token BLOB);
    CREATE TABLE ego_pose(token INTEGER PRIMARY KEY,x,y,qw,qx,qy,qz);
    CREATE TABLE lidar_pc(token INTEGER PRIMARY KEY,scene_token BLOB,timestamp,ego_pose_token);
    CREATE TABLE lidar_box(lidar_pc_token,track_token BLOB,x,y,yaw,vx,vy);
    CREATE TABLE scenario_tag(lidar_pc_token,type);
    INSERT INTO category VALUES (X'00','vehicle');
    INSERT INTO scenario_tag VALUES (0,'merging'),(0,'excluded');
    """)
    for key in range(1,6):
        db.execute("INSERT INTO track VALUES (?,?)", (bytes([key]),b"\x00"))
    for i in range(-10,41):
        db.execute("INSERT INTO lidar_pc VALUES (?,?,?,?)",(i,b"\xab",start+i*100000,i))
        db.execute("INSERT INTO ego_pose VALUES (?,?,0,1,0,0,0)", (i,i*1.5))
        for key in range(1,6):
            if key==2 and i==7:
                continue
            x=i*1.5-(29 if key==5 else 10)
            y=1 if key==3 and i==10 else 3.5
            if key==4:
                x=i*1.5+10
            db.execute("INSERT INTO lidar_box VALUES (?,?,?,?,0,15,0)",(i,bytes([key]),x,y))
    db.execute("INSERT INTO lidar_pc VALUES (77,X'CD',2700000,7)")
    db.execute("INSERT INTO lidar_box VALUES (77,X'02',0.5,3.5,0,15,0)")
    db.commit()
    db.close()


def check_fixture():
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/"fixture.db"
        fixture(path)
        with read_log(path) as db:
            selected=list(candidates(db))
            assert selected==[("AB",2000000,"merging")]
            hits=list(screen(db,*selected[0]))
            assert [r["track"] for r in hits]==["01","05"]
            assert all(len(r["frames"])==51 for r in hits)
            assert len(list(screen(db,"AB",2000000,"following_lane_with_lead")))==1
            try:
                db.execute("DELETE FROM track")
            except sqlite3.OperationalError as e:
                assert "readonly" in str(e).lower()
            else:
                raise AssertionError("reader opened database writable")


def run():
    check_fixture()
    logs=mini_logs()
    result=dict(sql_fixture="passed",logs=len(logs),real_log="not_available")
    if logs:
        with read_log(logs[0]) as db:
            count=db.execute("SELECT count(*) FROM scene").fetchone()[0]
            assert count>0
            first=next(candidates(db),None)
            hits=list(screen(db,*first)) if first else []
            result.update(real_log=logs[0].name,scenes=count,first_candidate=first,
                          eligible_at_first=len(hits))
    Path("results/np_log_check.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    run()
