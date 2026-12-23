#!/bin/bash
set -eu
cd "$(dirname "$0")"
export DYLD_LIBRARY_PATH="$PWD/../.conda-smarts/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
exec ../.conda-smarts/bin/python -B -s -m experiments.smart_smoke
