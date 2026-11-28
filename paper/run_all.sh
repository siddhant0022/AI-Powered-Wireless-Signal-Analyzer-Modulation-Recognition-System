#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_DIR="$ROOT_DIR/data"
OUT_DIR="$ROOT_DIR/results_paper"
ALL_TASKS=(
    mod_only
    radioml_snr
    sim_snr_only
    sim_snr_lambda_0p5
    sim_snr_lambda_1
    sim_snr_lambda_2
    sim_all_tuned
)
SEEDS=(2026 2027 2028)
TASKS_ARG=""
TASKS_WERE_SET=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --tasks)
            [[ $# -ge 2 ]] || { echo "Missing value for --tasks" >&2; exit 2; }
            TASKS_ARG="$2"
            TASKS_WERE_SET=true
            shift 2
            ;;
        --seeds)
            [[ $# -ge 2 ]] || { echo "Missing value for --seeds" >&2; exit 2; }
            IFS=',' read -r -a SEEDS <<< "$2"
            shift 2
            ;;
        --data-dir)
            [[ $# -ge 2 ]] || { echo "Missing value for --data-dir" >&2; exit 2; }
            DATA_DIR="$2"
            shift 2
            ;;
        --out-dir)
            [[ $# -ge 2 ]] || { echo "Missing value for --out-dir" >&2; exit 2; }
            OUT_DIR="$2"
            shift 2
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

contains() {
    local search="$1"
    shift
    local item
    for item in "$@"; do
        [[ "$item" == "$search" ]] && return 0
    done
    return 1
}

if [[ "$TASKS_WERE_SET" == true ]]; then
    [[ -n "$TASKS_ARG" ]] || { echo "--tasks cannot be empty" >&2; exit 2; }
    IFS=',' read -r -a REQUESTED_TASKS <<< "$TASKS_ARG"
    for task in "${REQUESTED_TASKS[@]}"; do
        contains "$task" "${ALL_TASKS[@]}" || {
            echo "Unknown task in --tasks: $task" >&2
            exit 2
        }
    done
    TASKS=()
    for task in "${ALL_TASKS[@]}"; do
        if contains "$task" "${REQUESTED_TASKS[@]}"; then
            TASKS+=("$task")
        fi
    done
else
    TASKS=("${ALL_TASKS[@]}")
fi

[[ ${#SEEDS[@]} -gt 0 ]] || { echo "--seeds cannot be empty" >&2; exit 2; }
for seed in "${SEEDS[@]}"; do
    [[ "$seed" =~ ^[0-9]+$ ]] || {
        echo "Invalid seed: $seed" >&2
        exit 2
    }
done

RUNS_PER_SEED=0
for task in "${TASKS[@]}"; do
    if [[ "$task" == mod_only ]]; then
        RUNS_PER_SEED=$((RUNS_PER_SEED + 2))
    else
        RUNS_PER_SEED=$((RUNS_PER_SEED + 1))
    fi
done
TOTAL=$((RUNS_PER_SEED * ${#SEEDS[@]}))
CURRENT=0

cd "$ROOT_DIR"
run_experiment() {
    local task="$1"
    local dataset="$2"
    local seed="$3"
    local run_folder
    if [[ "$task" == mod_only ]]; then
        if [[ "$dataset" == simulated ]]; then
            run_folder="mod_only_sim_s${seed}"
        else
            run_folder="mod_only_radioml_s${seed}"
        fi
    else
        run_folder="${task}_s${seed}"
    fi
    CURRENT=$((CURRENT + 1))
    printf '[%d/%d] %s dataset=%s seed=%s folder=%s\n' \
        "$CURRENT" "$TOTAL" "$task" "$dataset" "$seed" "$run_folder"
    "$PYTHON_BIN" paper/run_experiment.py \
        --task "$task" \
        --dataset "$dataset" \
        --seed "$seed" \
        --data-dir "$DATA_DIR" \
        --out-dir "$OUT_DIR"
}

for task in "${TASKS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        if [[ "$task" == mod_only ]]; then
            run_experiment "$task" simulated "$seed"
            run_experiment "$task" radioml "$seed"
        elif [[ "$task" == radioml_snr ]]; then
            run_experiment "$task" radioml "$seed"
        else
            run_experiment "$task" simulated "$seed"
        fi
    done
done
