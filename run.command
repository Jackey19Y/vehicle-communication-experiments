#!/bin/zsh
set -eu
cd "$(dirname "$0")"
if [[ ! -x .conda-env/bin/python || ! -f .conda-env/conda-meta/history ]]; then
  echo "项目的Conda环境不存在，请按README.md重建。"
  exit 1
fi
exec .conda-env/bin/python -I -B experiment.py "$@"
