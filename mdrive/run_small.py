"""Run a single selected small check in the project directory."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
choices = sorted(f.stem for f in (root / "experiments").glob("*.py") if not f.name.startswith("_"))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('experiment', choices=choices)
args = parser.parse_args()
env = os.environ.copy()
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    env[key] = "1"
try:
    result = subprocess.run([sys.executable, "-B", "-m", "experiments." + args.experiment],
                            cwd=root, env=env, timeout=9.0)
except subprocess.TimeoutExpired:
    sys.exit("Stopped at the 9-second limit.")
sys.exit(result.returncode)
