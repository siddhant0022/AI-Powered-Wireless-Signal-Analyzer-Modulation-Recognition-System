"""Run paper modulation-only experiments without changing the existing trainer."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset_loader import DATASET_FILES, MODULATIONS
from evaluate_snr import _compute_metrics
from model import load_model_checkpoint
from train import _predict, load_test_split, main as train_main

CHECKPOINT_SELECTION_RULE = "lowest validation modulation cross-entropy loss"


def _smoke_dataset(source_path, output_path, training_frames=512):
    """Sample each original split without changing its stored split assignment."""
    output_path = Path(output_path)
    if output_path.is_file():
        return output_path

    with np.load(source_path) as archive:
        X = archive["X"]
        mod = archive["mod"]
        snr = archive["snr"]
        split = archive["split"]
        anomaly = (
            archive["anomaly"]
            if "anomaly" in archive.files else np.zeros(len(mod), dtype=np.int8)
        )

    eligible = (anomaly == 0) & (mod >= 0)
    split_indices = {
        split_id: np.flatnonzero((split == split_id) & eligible)
        for split_id in (0, 1, 2)
    }
    eligible_train = split_indices[0]
    if len(eligible_train) < training_frames:
        raise ValueError(
            f"Smoke mode needs {training_frames} known normal training frames; "
            f"found {len(eligible_train)} in {source_path}"
        )

    keep_indices = []
    for split_id, count in ((0, training_frames), (1, 512), (2, 512)):
        candidates = split_indices[split_id]
        selected_count = min(count, len(candidates))
        if split_id == 0:
            selected_count = training_frames
        positions = np.linspace(
            0, len(candidates) - 1, selected_count, dtype=np.int64
        )
        keep_indices.append(candidates[positions])
    keep = np.zeros(len(split), dtype=bool)
    keep[np.concatenate(keep_indices)] = True
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(output_path.name + ".tmp")
    try:
        with open(temporary_path, "wb") as stream:
            np.savez_compressed(
                stream,
                X=X[keep],
                mod=mod[keep],
                snr=snr[keep],
                split=split[keep],
                anomaly=anomaly[keep],
            )
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return output_path


def _validation_accuracy_checkpoint(run_dir, history, X_test, mod_true,
                                    device, batch_size):
    epochs = history.get("epoch", [])
    accuracies = history.get("val_accuracy", [])
    if not epochs or len(epochs) != len(accuracies):
        return {
            "validation_accuracy_max": None,
            "test_accuracy_at_max_val_accuracy_epoch": None,
            "max_accuracy_checkpoint": None,
            "max_accuracy_checkpoint_note": (
                "Per-epoch validation accuracy is not available in history."
            ),
        }

    max_index = int(np.argmax(np.asarray(accuracies, dtype=np.float64)))
    max_epoch = int(epochs[max_index])
    checkpoint_path = None
    for candidate_name in ("best.pt", "last.pt"):
        candidate = run_dir / candidate_name
        if candidate.is_file():
            _, saved = load_model_checkpoint(candidate, map_location="cpu")
            if int(saved.get("epoch", -1)) == max_epoch:
                checkpoint_path = candidate
                break

    result = {
        "validation_accuracy_max": {
            "epoch": max_epoch,
            "accuracy": float(accuracies[max_index]),
        },
        "test_accuracy_at_max_val_accuracy_epoch": None,
        "max_accuracy_checkpoint": (
            checkpoint_path.name if checkpoint_path is not None else None
        ),
        "max_accuracy_checkpoint_note": (
            f"Checkpoint for validation-accuracy epoch {max_epoch} is saved as "
            f"{checkpoint_path.name}."
            if checkpoint_path is not None else
            f"No checkpoint was saved for validation-accuracy epoch {max_epoch}; "
            "only the validation-loss best and final-epoch checkpoints are retained."
        ),
    }
    if checkpoint_path is not None:
        max_accuracy_model, _ = load_model_checkpoint(
            checkpoint_path, map_location="cpu"
        )
        max_accuracy_model = max_accuracy_model.to(device).eval()
        predictions = _predict(max_accuracy_model, X_test, batch_size, device)
        result["test_accuracy_at_max_val_accuracy_epoch"] = float(
            np.mean(predictions == mod_true)
        )
    return result


def _build_metrics(run_name, dataset, seed, device, model, checkpoint,
                   data_path, run_dir, batch_size, wall_time_seconds, smoke,
                   effective_config):
    X_test, mod_true, snr_true = load_test_split(data_path)
    mod_pred = _predict(model, X_test, batch_size, device)
    evaluation = _compute_metrics(
        mod_true, mod_pred, snr_true, None, MODULATIONS
    )
    ranges = evaluation["modulation"]["accuracy_by_snr_range"]
    with open(run_dir / "history.json", encoding="utf-8") as stream:
        history = json.load(stream)

    return {
        "task": "mod_only",
        "dataset": dataset,
        "seed": seed,
        "run_name": run_name,
        "device": str(device),
        "smoke": bool(smoke),
        "effective_config": effective_config,
        "checkpoint_selection_rule": CHECKPOINT_SELECTION_RULE,
        "test_frames": evaluation["test_frames"],
        "modulation": {
            "overall_accuracy": evaluation["modulation"]["overall_accuracy"],
            "accuracy_by_snr_range": ranges,
            "accuracy_by_snr": evaluation["modulation"]["accuracy_by_snr"],
        },
        "snr_estimation": None,
        "parameter_count": sum(
            parameter.numel() for parameter in model.parameters()
        ),
        "best_epoch": int(checkpoint.get("best_epoch", 0)),
        "epochs_run": len(history["epoch"]),
        "wall_time_seconds": float(wall_time_seconds),
        **_validation_accuracy_checkpoint(
            run_dir, history, X_test, mod_true, device, batch_size
        ),
    }


def run_experiment(task, dataset, seed, data_dir, out_dir, smoke=False):
    if task != "mod_only":
        raise ValueError("This runner currently implements Task 1: mod_only")
    if dataset not in DATASET_FILES:
        raise ValueError(f"Unknown dataset: {dataset}")

    dataset_slug = "sim" if dataset == "simulated" else "radioml"
    base_run_name = f"{task}_{dataset_slug}_s{seed}"
    if smoke:
        smoke_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        run_name = f"{base_run_name}_{smoke_id}_{os.getpid()}"
        out_dir = Path(out_dir) / "_smoke"
    else:
        run_name = base_run_name
        out_dir = Path(out_dir)
    resolved_out_dir = out_dir.resolve()
    protected_roots = [
        path.resolve()
        for path in [ROOT / "results", *ROOT.glob("results_backup_*")]
    ]
    for protected_root in protected_roots:
        if (
            resolved_out_dir == protected_root
            or protected_root in resolved_out_dir.parents
        ):
            raise ValueError(
                f"Refusing to write paper results inside the protected directory "
                f"{protected_root}"
            )

    run_dir = out_dir / run_name
    metrics_path = run_dir / "metrics.json"
    for protected_root in protected_roots:
        legacy_run_dir = protected_root / run_name
        if legacy_run_dir.exists():
            raise FileExistsError(
                f"Run name {run_name!r} already exists in a protected results "
                f"directory: {legacy_run_dir}"
            )
    if not smoke and metrics_path.is_file():
        with open(metrics_path, encoding="utf-8") as stream:
            saved_metrics = json.load(stream)
        if saved_metrics.get("completed") is True:
            if any(saved_metrics.get(key) != value for key, value in {
                "task": task,
                "dataset": dataset,
                "seed": seed,
                "run_name": run_name,
            }.items()):
                raise ValueError(
                    f"{metrics_path} is complete but its run identity does not "
                    "match this request"
                )
            print(f"Skipping completed run: {run_name}")
            return metrics_path
        raise FileExistsError(
            f"{metrics_path} exists but is not marked completed; refusing to reuse it"
        )
    if run_dir.exists():
        raise FileExistsError(
            f"Run directory already exists without an eligible completion marker: "
            f"{run_dir}"
        )

    source_path = Path(data_dir) / DATASET_FILES[dataset]
    if not source_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {source_path}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    effective_epochs = 1 if smoke else 100
    effective_config = {
        "dataset": dataset,
        "seed": seed,
        "device": str(device),
        "epochs": effective_epochs,
        "full_run_epochs": 100,
        "patience": 15,
        "batch_size": 256,
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "scheduler": "ReduceLROnPlateau(factor=0.5, patience=3)",
        "random_phase_augmentation": True,
        "use_snr": False,
        "checkpoint_selection_rule": CHECKPOINT_SELECTION_RULE,
        "smoke_training_frames": 512 if smoke else None,
        "smoke_validation_test_frames": 512 if smoke else None,
    }
    print(
        f"{'SMOKE ' if smoke else ''}Starting {run_name} with effective config: "
        f"{json.dumps(effective_config, sort_keys=True)}",
        flush=True,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(exist_ok=False)
    training_path = (
        _smoke_dataset(source_path, run_dir / "smoke_dataset.npz")
        if smoke else source_path
    )
    train_args = [
        "--dataset", dataset,
        "--data", str(training_path),
        "--out-dir", str(out_dir),
        "--run-name", run_name,
        "--epochs", "1" if smoke else "100",
        "--batch-size", "256",
        "--lr", "1e-3",
        "--wd", "1e-4",
        "--patience", "15",
        "--device", str(device),
        "--seed", str(seed),
    ]

    started = time.perf_counter()
    train_main(train_args)
    wall_time_seconds = time.perf_counter() - started

    checkpoint_path = run_dir / "best.pt"
    model, checkpoint = load_model_checkpoint(checkpoint_path, map_location="cpu")
    model = model.to(device).eval()
    metrics = _build_metrics(
        run_name, dataset, seed, device, model, checkpoint, training_path,
        run_dir=run_dir,
        batch_size=256, wall_time_seconds=wall_time_seconds, smoke=smoke,
        effective_config=effective_config,
    )
    metrics["completed"] = True
    temporary_metrics_path = metrics_path.with_name(metrics_path.name + ".tmp")
    try:
        with open(temporary_metrics_path, "w", encoding="utf-8") as stream:
            json.dump(metrics, stream, indent=2)
            stream.write("\n")
        os.replace(temporary_metrics_path, metrics_path)
    finally:
        if temporary_metrics_path.exists():
            temporary_metrics_path.unlink()

    ranges = metrics["modulation"]["accuracy_by_snr_range"]
    print(
        f"{'SMOKE ' if smoke else ''}Completed {run_name}: "
        f"overall={metrics['modulation']['overall_accuracy']:.4f}, "
        f">=10dB={ranges['snr_ge_10_db']['accuracy']}, "
        f"0-9dB={ranges['snr_0_to_9_db']['accuracy']}, "
        f"<0dB={ranges['snr_lt_0_db']['accuracy']}"
    )
    return metrics_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("mod_only",), required=True)
    parser.add_argument(
        "--dataset", choices=("simulated", "radioml"), required=True
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results_paper")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    return run_experiment(
        args.task, args.dataset, args.seed, args.data_dir, args.out_dir,
        smoke=args.smoke,
    )


if __name__ == "__main__":
    main()
