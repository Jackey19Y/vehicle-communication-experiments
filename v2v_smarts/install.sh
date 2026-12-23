#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
envdir="$PWD/.conda-smarts"
mkdir -p .work v2v_smarts/logs
if [[ ! -x "$envdir/bin/python" ]]; then
    conda create -y -p "$envdir" --override-channels -c conda-forge python=3.9 pip 'pybullet>=3,<4' 'numpy<2' --no-default-packages
fi
rev=c113dd7425e2ab648ef224c94df4ccfb9f732d6e
build=$(mktemp -d "$PWD/.work/smarts.XXXXXX")
git -C SMARTS archive "$rev" | tar -xf - -C "$build"
export PYTHONNOUSERSITE=1
"$envdir/bin/python" -m pip install --no-build-isolation "$build[gymnasium,sumo]" gymnasium==0.29.1 eclipse-sumo==1.29.0 sumo-data==1.29.0 'matplotlib<3.10' 'numpy<2' 'shapely<2.1'
"$envdir/bin/python" -m pip check
"$envdir/bin/python" -m pip freeze > v2v_smarts/logs/freeze.txt
conda list -p "$envdir" --explicit > v2v_smarts/logs/conda-explicit.txt
