"""Read-only nuPlan v1.1 SQLite adapter for the IDEA-Sim interaction screen."""
from collections import defaultdict
from contextlib import closing
import math
import os
from pathlib import Path
import sqlite3

TAGS = ("changing_lane_left", "changing_lane_right", "on_pickup_dropoff",
        "merging", "following_lane_with_lead")


def mini_logs():
    base = Path(os.getenv("MDRIVE_ASSETS", "../study")).expanduser()
    data = Path(os.getenv("NUPLAN_DATA_ROOT", base/"nuplan/dataset")).expanduser()
    directory = data/"nuplan-v1.1/splits/mini"
    return sorted(directory.glob("*.db"))


def read_log(path):
    return closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True, timeout=.5))


def candidates(db):
    placeholders = ",".join("?" for _ in TAGS)
    sql = f"""SELECT hex(p.scene_token), p.timestamp, s.type
              FROM scenario_tag s JOIN lidar_pc p ON p.token=s.lidar_pc_token
              WHERE s.type IN ({placeholders}) ORDER BY p.timestamp, s.type"""
    yield from db.execute(sql, TAGS)


def vehicles(db, scene, start):
    # Demand continuous tracks in the same scene, including the full SMART history.
    sql = """SELECT p.timestamp, hex(b.track_token), b.x,b.y,b.yaw,b.vx,b.vy,
                    e.x,e.y,e.qw,e.qx,e.qy,e.qz
             FROM lidar_pc p JOIN ego_pose e ON p.ego_pose_token=e.token
             JOIN lidar_box b ON b.lidar_pc_token=p.token
             JOIN track t ON b.track_token=t.token
             JOIN category c ON c.token=t.category_token
             WHERE p.scene_token=? AND p.timestamp BETWEEN ? AND ?
               AND (c.name='vehicle' OR c.name LIKE 'vehicle.%')
             ORDER BY p.timestamp"""
    tracks = defaultdict(list)
    for rec in db.execute(sql, (bytes.fromhex(scene), start-1_050_000, start+4_050_000)):
        stamp, key, x,y,yaw,vx,vy,ex,ey,qw,qx,qy,qz = rec
        if not all(v is not None and math.isfinite(v) for v in rec[2:]):
            continue
        heading = math.atan2(2*(qw*qz+qx*qy), 1-2*(qy*qy+qz*qz))
        along = (ex-x)*math.cos(heading)+(ey-y)*math.sin(heading)
        lateral = (ey-y)*math.cos(heading)-(ex-x)*math.sin(heading)
        tracks[key].append((stamp,x,y,yaw,vx,vy,along,lateral))
    return tracks


def screen(db, scene, start, tag):
    """Return one-second histories + four-second continuations resampled to 10 Hz."""
    for key, track in vehicles(db, scene, start).items():
        # Do not interpolate across a track break. Select each frame within 45 ms.
        frames = {}
        for rec in track:
            i = round((rec[0]-start)/100000)
            offset = abs(rec[0]-start-100000*i)
            if offset <= 45000 and (i not in frames or offset<frames[i][0]):
                frames[i] = (offset,rec)
        if not all(i in frames for i in range(-10,41)):
            continue
        if tag=="following_lane_with_lead" and frames[0][1][6]>25:
            continue
        if all(5<=rec[6]<=35 and 2.5<=abs(rec[7])<=4.5
               for rec in track if start<=rec[0]<=start+4_000_000):
            yield dict(scene=scene,track=key,start_us=start,tag=tag,
                       frames=[frames[i][1] for i in range(-10,41)])
