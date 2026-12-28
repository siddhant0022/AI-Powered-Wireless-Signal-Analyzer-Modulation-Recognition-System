#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
py="${PYTHON_BIN:-python}"
export MPLBACKEND=Agg
case "${1:-validate}" in
  validate)
    if [[ ! -f data/signal_dataset.npz ]]; then
      "$py" build_dataset.py --seed 2026 --per-cell 100 --cfo-max 0.01
    fi
    "$py" - <<'PY'
from validate_and_plot import load_dataset, validate
checks, splits = validate(load_dataset("all"))
counts = [len(splits[k]["X"]) for k in ("train", "val", "test")]
print("Train, validation, test", counts)
if counts != [36100, 7741, 7659] or not all(ok for _, ok in checks):
    raise SystemExit("Standard dataset validation failed")
PY
    # Isolate pytest from shared Windows temp directories owned by other users.
    "$py" - <<'PY'
import subprocess
import sys
import tempfile

with tempfile.TemporaryDirectory() as tmp:
    subprocess.run([sys.executable, "-m", "pytest", "-q", "-rs",
                    "-p", "no:cacheprovider", "--basetemp", tmp + "/tests"],
                   check=True)
PY
    ;;
  checks)
    shift
    "$py" checks.py --data-dir "${DATA_DIR:-data}" "$@"
    ;;
  calibrate)
    shift
    "$py" -m paper.calibrate --data-dir "${DATA_DIR:-data}" "$@"
    ;;
  smoke|kaggle)
    mode="$1"
    shift
    if [[ "$mode" == smoke ]]; then
      defaults=(--device cpu --epochs 2 --smoke --out-dir "${OUT_DIR:-results_paper/_smoke/phase2}")
    else
      defaults=(--device cuda --epochs 60 --out-dir "${OUT_DIR:-/kaggle/working/results_paper/phase2}")
    fi
    "$py" -m paper.suite "${defaults[@]}" --data-dir "${DATA_DIR:-data}" "$@"
    ;;
  *) echo "Usage: bash reproduce.sh [validate|smoke|kaggle|calibrate|checks]" >&2; exit 2 ;;
esac
