"""Offline test for the Tier 1 importer. Never writes into the actual dataset."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import sqlite3
from setup_nuplan import check, extract, CITIES, MAP_INDEX


def run():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        maps, mini = root/"maps", root/"mini"
        maps.mkdir()
        mini.mkdir()
        with ZipFile(root/"maps.zip","w") as z:
            z.writestr("maps/maps/"+MAP_INDEX,'{"fixture":true}')
            for city in CITIES:
                z.writestr(f"maps/maps/{city}/1.0/map.gpkg",b"fixture")
            z.writestr("maps/sensor_blobs/camera.jpg",b"skip")
        extract(root/"maps.zip",maps,"maps")
        assert check(maps,"maps")=="four cities"
        assert len(list(maps.rglob("*.gpkg")))==4 and not list(maps.rglob("*.jpg"))

        db = sqlite3.connect(root/"test.db")
        db.executescript("CREATE TABLE scene(id INTEGER); INSERT INTO scene VALUES(1);")
        db.close()
        with ZipFile(root/"mini.zip","w") as z:
            for i in range(64):
                z.write(root/"test.db",f"data/cache/mini/scene_{i}.db")
            z.writestr("sensor_blobs/fake.db",b"skip")
            z.writestr("data/cache/val/scene_val.db",b"skip")
        for _ in range(2):
            extract(root/"mini.zip",mini,"mini")
            assert check(mini,"mini")=="64 logs, 64 scenes"
        target=mini/"scene_0.db"
        target.write_bytes(b"existing")
        try:
            extract(root/"mini.zip",mini,"mini")
        except ValueError:
            assert target.read_bytes()==b"existing"
        else:
            raise AssertionError("unexpected overwrite")
        with ZipFile(root/"bad.zip","w") as z:
            z.writestr("../escape.db",b"unsafe")
        try:
            extract(root/"bad.zip",mini,"mini")
        except ValueError:
            assert not (root/"escape.db").exists()
        else:
            raise AssertionError("unsafe member accepted")
        print("PASS: offline ZIP layout, 64 SQLite fixtures, exclusions, rerun, file protection")


if __name__=="__main__":
    run()
