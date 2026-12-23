#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
export HOME="$PWD/.work/smarts-home" PYTHONNOUSERSITE=1
unset PYTHONPATH SUMO_HOME
export PATH="$PWD/.conda-smarts/bin:$PATH"
unset DYLD_LIBRARY_PATH
dir="${1:?Please specify the complete four-case results directory}"
for step in check plot movie; do
  "$PWD/.conda-smarts/bin/python" -B "v2v_smarts/bypass/$step.py" "$dir"
done
