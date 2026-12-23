#!/bin/bash
set -eu
cd "$(dirname "$0")"
python=../../.conda-smarts/bin/python
archive=v1.0-trainval_meta.tgz
version=v1.0-trainval
tmp=$(mktemp -d .trainval.XXXXXXXX)
trap 'rm -rf "$tmp"' EXIT

validate() {
    "$python" -B -c 'import json,sys,pathlib
folder=pathlib.Path(sys.argv[1])
for table in ("scene","sample","sample_data","sample_annotation","instance","ego_pose","category","attribute"):
    if not (folder/(table+".json")).is_file():
        sys.exit("Missing table: "+table)
if len(json.loads((folder/"scene.json").read_text())) != 850:
    sys.exit("Expected 850 Trainval scenes")' "$1"
}

if [[ ! -d "$version" ]]; then
    source_file="$archive"
    if [[ ! -f "$source_file" && -f "$HOME/Downloads/$archive" ]]; then
        source_file="$HOME/Downloads/$archive"
    fi
    if [[ ! -f "$source_file" ]]; then
        if [[ $# == 0 ]]; then
            set -- "https://www.nuscenes.org/data/$archive" \
                "https://motional-nuscenes.s3.amazonaws.com/public/v1.0/$archive"
        fi
        source_file="$tmp/$archive"
        for url in "$@"; do
            if curl -fL --proto '=https' --connect-timeout 15 --max-filesize 1500000000 -o "$source_file" "$url" &&
                gzip -t "$source_file"; then
                break
            fi
            rm -f "$source_file"
        done
    fi
    if [[ ! -f "$source_file" ]]; then
        echo "Download $archive from https://www.nuscenes.org/download to Downloads and rerun." >&2
        exit 1
    fi
    tar -xzf "$source_file" -C "$tmp" --exclude 'maps' --exclude 'samples' --exclude 'sweeps'
    validate "$tmp/$version"
    mv "$tmp/$version" "$version"
    if [[ "$source_file" == "$tmp/$archive" ]]; then
        mv -n "$source_file" "$archive"
    fi
else
    validate "$version"
fi
exec "$python" -Bu audit_signals.py --split trainval
