#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export HOME="$PWD/.work/smarts-home" PYTHONNOUSERSITE=1 PYTHONHASHSEED=0
unset PYTHONPATH SUMO_HOME
export PATH="$PWD/.conda-smarts/bin:$PATH"
"$PWD/.conda-smarts/bin/python" -Bu v2v_smarts/incident.py
