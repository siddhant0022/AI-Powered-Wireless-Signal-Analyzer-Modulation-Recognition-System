#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_DIR="${DATA_DIR:-$ROOT_DIR/data}"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/results_paper}"
DATASETS=(simulated radioml)
SEEDS=(2026 2027 2028)
TOTAL=$((${#DATASETS[@]} * ${#SEEDS[@]}))
CURRENT=0

cd "$ROOT_DIR"
for dataset in "${DATASETS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        CURRENT=$((CURRENT + 1))
        printf '[%d/%d] mod_only dataset=%s seed=%s\n' \
            "$CURRENT" "$TOTAL" "$dataset" "$seed"
        "$PYTHON_BIN" paper/run_experiment.py \
            --task mod_only \
            --dataset "$dataset" \
            --seed "$seed" \
            --data-dir "$DATA_DIR" \
            --out-dir "$OUT_DIR"
    done
done
