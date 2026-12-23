#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export HOME="$PWD/.work/smarts-home" PYTHONNOUSERSITE=1 PYTHONHASHSEED=0
unset PYTHONPATH SUMO_HOME
export PATH="$PWD/.conda-smarts/bin:$PATH"
export DYLD_LIBRARY_PATH="$PWD/.conda-smarts/lib"
py="$PWD/.conda-smarts/bin/python"
b=v2v_smarts/bypass
out="results_bypass/no_f3_$(date +%Y%m%d_%H%M%S)"
mkdir "$out"
echo "$out"
"$py" -Bu "$b/no_f3.py" "$out" 2>&1 | tee "$out/run.log"
unset DYLD_LIBRARY_PATH
"$py" -Bu "$b/no_f3_check.py" "$out" 2>&1 | tee "$out/verification.log"
"$py" -Bu "$b/no_f3_plot.py" "$out"
"$py" -Bu "$b/no_f3_movie.py" "$out" 2>&1 | tee "$out/movie.log"
