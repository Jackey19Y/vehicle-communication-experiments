"""Load one real nuPlan mini scenario with the official devkit, read-only."""
import importlib.util
import json
import os
from pathlib import Path

from src.nuplan_log import candidates, mini_logs, read_log, screen


def inspect_scene(log, maps, data):
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario import NuPlanScenario

    with read_log(log) as db:
        candidate = next(candidates(db),None)
        if candidate is None:
            return dict(status="no_eligible_tag_in_first_log", log=log.name)
        scene, timestamp, tag = candidate
        token,region=db.execute(
            """SELECT lower(hex(p.token)), l.map_version
               FROM lidar_pc p JOIN lidar s ON s.token=p.lidar_token
               JOIN log l ON l.token=s.log_token
               WHERE p.scene_token=? AND p.timestamp=?""",
            (bytes.fromhex(scene), timestamp)).fetchone()
        tracks = list(screen(db, *candidate))
    scenario = NuPlanScenario(
        data_root=str(data), log_file_load_path=str(log), initial_lidar_token=token,
        initial_lidar_timestamp=timestamp, scenario_type=tag, map_root=str(maps),
        map_version="nuplan-maps-v1.0", map_name=region, scenario_extraction_info=None,
        ego_vehicle_parameters=get_pacifica_parameters())
    ego = scenario.get_ego_state_at_iteration(0)
    assert scenario.get_time_point(0).time_us == timestamp
    assert scenario.map_api.map_name
    objects = scenario.get_tracked_objects_at_iteration(0).tracked_objects.tracked_objects
    ids = {o.track_token.lower() for o in objects if o.track_token}
    assert all(hit["track"].lower() in ids for hit in tracks)
    return dict(status="scenario_loaded",log=log.name,token=token,timestamp_us=timestamp,
                region=region,tag=tag,tracked_objects=len(objects),eligible_tracks=len(tracks),
                speed_mps=ego.dynamic_car_state.speed)


def run():
    root=Path(os.environ.get("MDRIVE_ASSETS","../study")).expanduser()
    data=Path(os.environ.get("NUPLAN_DATA_ROOT",root/"nuplan/dataset")).expanduser().resolve()
    maps=Path(os.environ.get("NUPLAN_MAPS_ROOT",data/"maps")).expanduser().resolve()
    logs=mini_logs()
    missing=[]
    if importlib.util.find_spec("nuplan") is None:
        missing.append("nuplan-devkit")
    if not logs:
        missing.append("nuplan-v1.1 mini SQLite logs")
    if not (maps/"nuplan-maps-v1.0.json").is_file() or not any(maps.rglob("*.gpkg")):
        missing.append("nuplan-maps-v1.0 index and GeoPackage")
    if missing:
        report=dict(status="blocked", missing=missing, data_root=str(data), maps_root=str(maps))
    else:
        report=inspect_scene(logs[0].resolve(), maps, data)
    Path("results/np_platform.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)
    if report["status"]!="scenario_loaded":
        raise SystemExit(2)


if __name__=="__main__":
    run()
