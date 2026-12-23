#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONNOUSERSITE=1
unset PYTHONPATH DYLD_LIBRARY_PATH
b=v2v_smarts/bypass
if [[ $# == 0 || "$1" == --all ]]; then
    cases=(direct free oldmap midpoint)
    if [[ "${1-}" == --all ]]; then
        cases+=(native centre unlit nearest whole width chunk prune direct_7 direct_21 direct_73 direct_123 midpoint_7 midpoint_21 midpoint_73 midpoint_123 midcfg fast fastmid)
    fi
    log=$(mktemp "$PWD/.work/direct.XXXXXX")
    "$b/direct.command" "${cases[@]}" | tee "$log"
    out=$(head -n 1 "$log")
    test -s "$out/direct_frames.csv"
    mv "$log" "$out/run.log"
else
    out=$1
fi
"$b/direct_test.command" "$out" | tee "$out/test.log"
.conda-smarts/bin/python -B "$b/direct_check.py" "$out" | tee "$out/verification.log"
.conda-smarts/bin/python -B "$b/direct_movie.py" "$out" | tee -a "$out/verification.log"
echo "$out"
