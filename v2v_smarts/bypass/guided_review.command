#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONNOUSERSITE=1
unset PYTHONPATH DYLD_LIBRARY_PATH
b=v2v_smarts/bypass
if [ "$#" -eq 0 ]; then
    log=$(mktemp "$PWD/.work/guided.XXXXXX")
    "$b/guided.command" | tee "$log"
    out=$(head -n 1 "$log")
    test -s "$out/guided_frames.csv"
    mv "$log" "$out/run.log"
else
    out=$1
fi
.conda-smarts/bin/python -B "$b/guided_check.py" "$out" | tee "$out/verification.log"
.conda-smarts/bin/python -B "$b/guided_movie.py" "$out" | tee -a "$out/verification.log"
echo "$out"
