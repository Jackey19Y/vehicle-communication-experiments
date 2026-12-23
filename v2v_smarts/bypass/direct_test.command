#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
export HOME="$PWD/.work/smarts-home" PYTHONNOUSERSITE=1 PYTHONHASHSEED=0
unset PYTHONPATH SUMO_HOME
export PATH="$PWD/.conda-smarts/bin:$PATH"
export DYLD_LIBRARY_PATH="$PWD/.conda-smarts/lib"
exec "$PWD/.conda-smarts/bin/python" -Bu v2v_smarts/bypass/direct_test.py "$@"
