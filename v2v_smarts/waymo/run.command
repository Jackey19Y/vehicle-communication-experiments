#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export HOME="$PWD/.work/smarts-home" PYTHONPATH="$PWD/v2v_smarts" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
py=.conda-smarts/bin/python
w=v2v_smarts/waymo
"$py" -u "$w/intervene.py" 2>&1 | tee "$w/latest.log"
out=$(grep '^/.*/results_waymo/' "$w/latest.log" | head -1)
"$py" "$w/movie.py" "$out"
