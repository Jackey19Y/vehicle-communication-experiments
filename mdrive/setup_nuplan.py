"""Deploy Tier 0 and Tier 1 of report/NUPLAN_DOWNLOAD_PLAN.md, without sensor blobs.

Default: use local files in study/sources. --fetch also tries pinned Git
repositories and the two named archives on the documented public mirrors.
Override sources with NUPLAN_MAPS_URL, NUPLAN_MINI_URL and BOSCH_CKPT_URL.
"""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sqlite3
import subprocess
import tempfile
import urllib.parse
import urllib.request
import zipfile
import zlib

from experiments.np0_smoke import ASSETS, BASE, REV, SMART

BOSCH = "1092c1ad0005e667e12f631b435d49cb8f80c704"
CITIES = ("sg-one-north", "us-ma-boston", "us-nv-las-vegas-strip",
          "us-pa-pittsburgh-hazelwood")
MAP_INDEX = "nuplan-maps-v1.0.json"
ARCHIVES = {"maps": "nuplan-maps-v1.0.zip", "mini": "nuplan-v1.1_mini.zip"}


def checkout(dest, repo, rev):
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            path = Path(tmp)/"repo"
            env = dict(os.environ, GIT_LFS_SKIP_SMUDGE="1", GIT_TERMINAL_PROMPT="0")
            subprocess.run(["git", "clone", "--no-checkout", "--filter=blob:none",
                            "https://github.com/"+repo+".git", str(path)], check=True, env=env)
            subprocess.run(["git", "-C", str(path), "checkout", "--detach", rev],
                           check=True, env=env)
            path.rename(dest)
    actual = subprocess.check_output(["git", "-C", str(dest), "rev-parse", "HEAD"], text=True)
    if actual.strip()!=rev:
        raise ValueError(f"Unexpected revision in {dest}")


def matches(path, expected):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()==expected


def download(url, target, limit):
    if urllib.parse.urlsplit(url).scheme!="https":
        raise ValueError("HTTPS required")
    part = target.with_name(target.name+".part")
    if part.is_symlink():
        raise ValueError("Unsafe partial file")
    # Keep signed URLs out of command-line arguments and progress messages.
    config = 'url = '+json.dumps(url)+'\n'
    result = subprocess.run(["curl","-q","--config","-","--proto","=https","-fsSL",
                             "--connect-timeout","6","--retry","1","--retry-delay","1",
                             "--max-filesize",str(limit),"-C","-","-o",str(part)],
                            input=config,text=True,capture_output=True)
    if result.returncode:
        raise OSError(f"curl exit {result.returncode} for {target.name}")
    return part


def model_file(target, repo, rev, path, fetch):
    expected = ASSETS[target]
    if target.exists() and matches(target, expected):
        return
    pointer = False
    if target.is_file() and target.stat().st_size<1024:
        pointer = target.read_bytes().startswith(b"version https://git-lfs.github.com/")
    if target.exists() and not pointer:
        raise ValueError(f"Hash mismatch, original preserved: {target}")
    candidates = [BASE/"sources"/Path(path).name, BASE/"interactive-closed-loop"/path]
    source = next((p for p in candidates if p.is_file() and matches(p,expected)), None)
    if not source and fetch:
        url = f"https://media.githubusercontent.com/media/{repo}/{rev}/{path}"
        if target.name=="bosch.ckpt":
            url = os.getenv("BOSCH_CKPT_URL",url)
        source = download(url, BASE/"sources"/target.name, 600*1024**2)
        if not matches(source,expected):
            raise ValueError(f"Rejected {source.name} (SHA-256 mismatch)")
    if not source or not target.parent.is_dir():
        raise FileNotFoundError(str(target))
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp)/target.name
        shutil.copyfile(source,staged)
        if not matches(staged,expected):
            raise ValueError(f"Invalid copy {target}")
        staged.replace(target)


def mirror_url(kind):
    direct = os.getenv("NUPLAN_"+kind.upper()+"_URL")
    if direct:
        return direct
    name = ARCHIVES[kind]
    repos = ["pengxiang/nuplan_maps", "kesai-labs/nuPlan"] if kind=="maps" else ["kesai-labs/nuPlan"]
    for host in ("https://huggingface.co","https://hf-mirror.com"):
        for repo in repos:
            try:
                with urllib.request.urlopen(f"{host}/api/datasets/{repo}",timeout=5) as f:
                    meta=json.load(f)
                for item in meta["siblings"]:
                    p=PurePosixPath(item["rfilename"])
                    if p.name==name and "sensor" not in str(p).lower() and ".." not in p.parts:
                        return f"{host}/datasets/{repo}/resolve/main/{urllib.parse.quote(str(p))}"
            except (OSError,KeyError,ValueError):
                continue
    raise FileNotFoundError(f"{name} unavailable via mirrors or authorized URL")


def members(z,kind):
    chosen={}
    for entry in z.infolist():
        p=PurePosixPath(entry.filename)
        if p.is_absolute() or ".." in p.parts or "\\" in entry.filename:
            raise ValueError("Invalid ZIP path")
        if entry.is_dir() or any("sensor" in a.lower() or a.startswith(".") or
                                 a=="__MACOSX" for a in p.parts):
            continue
        if kind=="mini":
            if p.suffix!=".db" or "val" in p.parts or "train" in p.parts:
                continue
            key=Path(p.name)
        elif p.name==MAP_INDEX:
            key=Path(p.name)
        else:
            start=next((i for i,v in enumerate(p.parts) if v in CITIES),None)
            if start is None or p.suffix.lower() not in (".gpkg",".json",".npy",".npz",".gpkg-wal",".bin",".pkl"):
                continue
            key=Path(*p.parts[start:])
        if key in chosen:
            raise ValueError(f"Duplicate archive member: {key}")
        chosen[key]=entry
    if not chosen or (kind=="maps" and Path(MAP_INDEX) not in chosen):
        raise ValueError(f"Not a {kind} archive")
    return chosen


def extract(archive, dest, kind):
    with zipfile.ZipFile(archive) as z:
        entries=members(z,kind)
        size=sum(e.file_size for e in entries.values())
        if size>32*1024**3 or size>shutil.disk_usage(dest).free:
            raise ValueError("Archive exceeds Tier 1 disk budget")
        for rel,entry in entries.items():
            path=dest/rel
            if not path.resolve().is_relative_to(dest.resolve()):
                raise ValueError("Destination escapes dataset")
            path.parent.mkdir(exist_ok=True,parents=True)
            if path.exists():
                crc=0
                with path.open("rb") as f:
                    for buf in iter(lambda:f.read(1024**2),b""):
                        crc=zlib.crc32(buf,crc)
                if path.stat().st_size!=entry.file_size or crc!=entry.CRC:
                    raise ValueError(f"Different existing file preserved: {path}")
                continue
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                stage=Path(tmp)/"data"
                with z.open(entry) as src, stage.open("wb") as dst:
                    shutil.copyfileobj(src,dst,1024**2)
                stage.rename(path)


def check(dest,kind):
    if kind=="maps":
        index=dest/MAP_INDEX
        if not index.is_file() or not json.loads(index.read_text()):
            raise ValueError("Missing or empty map index")
        for city in CITIES:
            if not any((dest/city).rglob("*.gpkg")):
                raise ValueError("Missing map for "+city)
        return "four cities"
    logs=sorted(dest.glob("*.db"))
    if len(logs)!=64:
        raise ValueError(f"Expected 64 mini logs, found {len(logs)}")
    total=0
    for log in logs:
        uri=log.resolve().as_uri()+"?mode=ro"
        with contextlib.closing(sqlite3.connect(uri,uri=True,timeout=.5)) as db:
            count=db.execute("SELECT count(*) FROM scene").fetchone()[0]
            if count<=0:
                raise ValueError("Empty scene table: "+log.name)
            total+=count
    return f"{len(logs)} logs, {total} scenes"


def dataset(kind,dest,fetch):
    try:
        return check(dest,kind)
    except (ValueError,sqlite3.Error):
        pass
    name=ARCHIVES[kind]
    local=[BASE/"sources"/name,BASE/name,Path.home()/"Downloads"/name]
    archive=next((f for f in local if f.is_file()),None)
    if not archive:
        if not fetch:
            raise FileNotFoundError(str(local[0]))
        part=download(mirror_url(kind),local[0],6*1024**3)
        with zipfile.ZipFile(part) as z:
            members(z,kind)
        part.rename(local[0])
        archive=local[0]
    extract(archive,dest,kind)
    return check(dest,kind)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch",action="store_true")
    args=parser.parse_args()
    if not os.getenv("MDRIVE_ASSETS"):
        os.chdir(Path(__file__).resolve().parent)
    root=BASE/"nuplan/dataset"
    destinations={"maps":root/"maps","mini":root/"nuplan-v1.1/splits/mini"}
    for folder in (BASE/"sources",BASE/"nuplan/exp",root/"nuplan-v1.1/sensor_blobs",
                   *destinations.values()):
        folder.mkdir(parents=True,exist_ok=True)
    status={}
    def attempt(label,fn,*params):
        try:
            status[label]=dict(ok=True,detail=fn(*params) or "verified")
        except (OSError,ValueError,sqlite3.Error,zipfile.BadZipFile,subprocess.CalledProcessError) as exc:
            status[label]=dict(ok=False,detail=str(exc))
        print(label,status[label],flush=True)
    for path,repo,rev in [(SMART,"rainmaker22/SMART",REV),
                          (BASE/"interactive-closed-loop","boschresearch/interactive-closed-loop",BOSCH)]:
        if args.fetch or path.is_dir():
            attempt(repo,checkout,path,repo,rev)
        else:
            status[repo]=dict(ok=False,detail="missing")
    for p in ASSETS:
        if p.name=="bosch.ckpt":
            spec=("boschresearch/interactive-closed-loop",BOSCH,"checkpoint/epoch=07_1180.ckpt")
        else:
            spec=("rainmaker22/SMART",REV,"smart/tokens/"+p.name)
        attempt(p.name,model_file,p,*spec,args.fetch and (p==BASE/"sources/bosch.ckpt" or SMART.exists()))
    for kind,dest in destinations.items():
        attempt(kind,dataset,kind,dest,args.fetch)
    (BASE/"deployment.json").write_text(json.dumps(status,indent=2)+"\n")
    if not all(x["ok"] for x in status.values()):
        raise SystemExit(2)


if __name__=="__main__":
    main()
