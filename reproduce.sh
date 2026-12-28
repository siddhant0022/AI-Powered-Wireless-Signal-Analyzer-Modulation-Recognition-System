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
  smoke|kaggle)
    data="${DATA_DIR:-data}/signal_dataset.npz"
    [[ -f "$data" ]] || { echo "Missing $data" >&2; exit 1; }
    if [[ "$1" == smoke ]]; then
      device=cpu
      epochs=2
      seeds=(2026)
      out="${OUT_DIR:-results_paper/_smoke}"
    else
      device=cuda
      epochs=60
      seeds=(2026 2027 2028)
      out="${OUT_DIR:-/kaggle/working/results_paper}"
      "$py" -c 'import torch; print(torch.cuda.get_device_name(0))'
    fi
    for seed in "${seeds[@]}"; do
      name="sim_all_${epochs}e_s${seed}"
      [[ ! -e "$out/$name" ]] || { echo "Choose a fresh OUT_DIR for $name" >&2; exit 1; }
      "$py" train.py --dataset simulated --data "$data" --device "$device" \
        --use-snr --use-anomaly --use-anomaly-type --seed "$seed" \
        --lambda-snr 1 --lambda-anom 0.5 --lambda-type 1 --snr-loss-beta 1 \
        --epochs "$epochs" --batch-size 256 --lr 0.001 --wd 0.0001 \
        --out-dir "$out" --run-name "$name"
    done
    ;;
  *) echo "Usage: bash reproduce.sh [validate|smoke|kaggle]" >&2; exit 2 ;;
esac
