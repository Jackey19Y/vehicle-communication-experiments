#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
b=v2v_smarts/bypass
log=$(mktemp "$PWD/.work/capture.XXXXXX")
"$b/diagnose.command" capture | tee "$log"
out=$(head -n 1 "$log")
test -s "$out/inputs.json"
mv "$log" "$out/capture.log"
"$b/diagnose.command" closed "$out" type pad fixed axle | tee "$out/closed.log"
for name in probe long select cautious; do
    target="$name"
    if [ "$name" = select ]; then target=selection; fi
    "$b/diagnose.command" "$name" "$out" | tee "$out/$target.log"
done
export PYTHONNOUSERSITE=1
unset PYTHONPATH
.conda-smarts/bin/python -B "$b/audit_plot.py" "$out" | tee "$out/verification.log"
echo "$out"
