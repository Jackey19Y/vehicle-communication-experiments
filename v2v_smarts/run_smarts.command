#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HOME="$PWD/.work/smarts-home" MPLCONFIGDIR="$PWD/.work/mpl"
export PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1
unset PYTHONPATH SUMO_HOME
mkdir -p "$HOME" "$MPLCONFIGDIR"
export PATH="$PWD/.conda-smarts/bin:$PATH"
py="$PWD/.conda-smarts/bin/python"
if [[ $# -gt 0 ]]; then
    "$py" -B -u v2v_smarts/runner.py "$@"
    exit
fi
"$py" -B -m unittest discover -v -s v2v_smarts/tests -t v2v_smarts
"$py" -B -u v2v_smarts/batch.py
