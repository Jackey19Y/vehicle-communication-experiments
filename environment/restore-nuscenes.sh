#!/bin/bash
# Extract only the verified official local archives. Do not replace existing files.
set -euo pipefail
cd "$(dirname "$0")/.."
shasum -a 256 -c environment/archives.sha256
cd study/nuscenes
tar -xzkf v1.0-mini.tgz maps samples sweeps v1.0-mini
tar -xzkf v1.0-trainval_meta.tgz v1.0-trainval
unzip -nq can_bus.zip 'can_bus/*'
