#!/bin/bash
# Restore only the requested prefix on Apple Silicon. Never install into base.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
  env|smarts) name=$1 ;;
  *) echo 'Usage: bash environment/restore.sh env|smarts' >&2; exit 2 ;;
esac
[[ "$(uname -sm)" == "Darwin arm64" ]] || { echo 'The lock files target macOS arm64.' >&2; exit 1; }
prefix="$PWD/.conda-$name"
[[ ! -e "$prefix" ]] || { echo "Prefix already exists: $prefix" >&2; exit 1; }
if [[ "$name" == smarts ]]; then
    rev=$(git rev-parse HEAD:SMARTS)
    git -C SMARTS cat-file -e "$rev^{commit}" || { echo 'Initialize the SMARTS submodule first.' >&2; exit 1; }
fi
conda create -y --prefix "$prefix" --no-default-packages --override-channels -c conda-forge --file "environment/$name-osx-arm64.txt"
py="$prefix/bin/python"
export PYTHONNOUSERSITE=1
unset PYTHONPATH
if [[ "$name" == env ]]; then
    "$py" -IB test_experiment.py
    exit
fi
mkdir -p .work/smarts-home
build=$(mktemp -d "$PWD/.work/restore-smarts.XXXXXXXX")
git -C SMARTS archive "$rev" | tar -xf - -C "$build"
"$py" -m pip install --no-deps -r environment/smarts-pip.txt
"$py" -m pip install --no-deps --no-build-isolation "$build"
MAX_JOBS=2 "$py" -m pip install --no-deps --no-build-isolation torch-cluster==1.6.3
"$py" -m pip check
