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
from model import load_model_checkpoint, unpack_model_output
from train import _predict, load_test_split, main as train_main

CHECKPOINT_SELECTION_RULE = "lowest validation modulation cross-entropy loss"
SNR_CHECKPOINT_SELECTION_RULE = "val_mod_acc - 0.5 * val_snr_mae_db / 20"
ANOMALY_CHECKPOINT_SELECTION_RULE = (
    "val_mod_acc - 0.5 * val_snr_mae_db / 20 + val_anomaly_f1 "
    "(anomaly threshold=0.5)"
)
TASK_SPECS = {
    "mod_only": {
        "dataset": None, "use_snr": False, "use_anomaly": False,
        "use_anomaly_type": False, "lambda_snr": 1.0, "snr_loss_beta": 1.0,
        "lambda_anom": 0.5, "lambda_type": 1.0,
    },
    "radioml_snr": {
        "dataset": "radioml", "use_snr": True, "use_anomaly": False,
        "use_anomaly_type": False, "lambda_snr": 5.0, "snr_loss_beta": 0.1,
        "lambda_anom": 0.5, "lambda_type": 1.0,
    },
    "sim_snr_only": {
        "dataset": "simulated", "use_snr": True, "use_anomaly": False,
        "use_anomaly_type": False, "lambda_snr": 5.0, "snr_loss_beta": 0.1,
        "lambda_anom": 0.5, "lambda_type": 1.0,
    },
    "sim_snr_lambda_0p5": {
        "dataset": "simulated", "use_snr": True, "use_anomaly": False,
        "use_anomaly_type": False, "lambda_snr": 0.5, "snr_loss_beta": 0.1,
        "lambda_anom": 0.5, "lambda_type": 1.0,
    },
    "sim_snr_lambda_1": {
        "dataset": "simulated", "use_snr": True, "use_anomaly": False,
        "use_anomaly_type": False, "lambda_snr": 1.0, "snr_loss_beta": 0.1,
        "lambda_anom": 0.5, "lambda_type": 1.0,
    },
    "sim_snr_lambda_2": {
        "dataset": "simulated", "use_snr": True, "use_anomaly": False,
        "use_anomaly_type": False, "lambda_snr": 2.0, "snr_loss_beta": 0.1,
        "lambda_anom": 0.5, "lambda_type": 1.0,
    },
    "sim_all_tuned": {
        "dataset": "simulated", "use_snr": True, "use_anomaly": True,
        "use_anomaly_type": True, "lambda_snr": 5.0, "snr_loss_beta": 0.1,
        "lambda_anom": 0.5, "lambda_type": 1.0,
    },
}


def _smoke_dataset(source_path, output_path, training_frames=512,
                   include_anomalies=False):
    """Sample each original split without changing its stored split assignment."""
    output_path = Path(output_path)
    if output_path.is_file():
        return output_path

    with np.load(source_path) as archive:
        arrays = {key: archive[key] for key in archive.files}
        mod = archive["mod"]
        split = arrays["split"]
        anomaly = (
            arrays["anomaly"]
            if "anomaly" in arrays else np.zeros(len(mod), dtype=np.int8)
        )

    eligible = (
        np.ones(len(mod), dtype=bool)
        if include_anomalies else (anomaly == 0) & (mod >= 0)
    )
    split_indices = {
        split_id: np.flatnonzero((split == split_id) & eligible)
        for split_id in (0, 1, 2)
    }
    eligible_train = split_indices[0]
    if len(eligible_train) < training_frames:
        raise ValueError(
            f"Smoke mode needs {training_frames} eligible training frames; "
            f"found {len(eligible_train)} in {source_path}"
        )

    def select_indices(candidates, count):
        if not include_anomalies:
            positions = np.linspace(
                0, len(candidates) - 1, count, dtype=np.int64
            )
            return candidates[positions]
        normal_candidates = candidates[
            (anomaly[candidates] == 0) & (mod[candidates] >= 0)
        ]
        anomaly_candidates = candidates[anomaly[candidates] == 1]
        if not len(normal_candidates) or not len(anomaly_candidates):
            raise ValueError(
                "Anomaly smoke splits must contain normal and anomaly frames"
            )
        normal_count = min((count + 1) // 2, len(normal_candidates))
        anomaly_count = min(count - normal_count, len(anomaly_candidates))
        if normal_count + anomaly_count < count:
            normal_count += min(
                count - normal_count - anomaly_count,
                len(normal_candidates) - normal_count,
            )
        if normal_count + anomaly_count < count:
            anomaly_count += min(
                count - normal_count - anomaly_count,
                len(anomaly_candidates) - anomaly_count,
            )
        selected = []
        for pool, selected_count in (
            (normal_candidates, normal_count),
            (anomaly_candidates, anomaly_count),
        ):
            positions = np.linspace(
                0, len(pool) - 1, selected_count, dtype=np.int64
            )
            selected.append(pool[positions])
        return np.concatenate(selected)

    keep_indices = []
    for split_id, count in ((0, training_frames), (1, 512), (2, 512)):
        candidates = split_indices[split_id]
        selected_count = min(count, len(candidates))
        if split_id == 0:
            selected_count = training_frames
        keep_indices.append(select_indices(candidates, selected_count))
    keep = np.zeros(len(split), dtype=bool)
    keep[np.concatenate(keep_indices)] = True
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(output_path.name + ".tmp")
    try:
        with open(temporary_path, "wb") as stream:
            np.savez_compressed(
                stream,
                **{key: value[keep] for key, value in arrays.items()},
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


def _predict_multitask(model, data, device, batch_size):
    X = torch.as_tensor(data["X"], dtype=torch.float32, device=device)
    modulation_predictions = []
    snr_predictions = []
    with torch.inference_mode():
        for start in range(0, len(X), batch_size):
            batch = X[start:start + batch_size]
            mod_logits, snr_pred, _, _ = unpack_model_output(model(batch))
            if snr_pred is None:
                raise ValueError("SNR-enabled model did not return snr_pred")
            modulation_predictions.append(mod_logits.argmax(dim=1).cpu().numpy())
            snr_predictions.append(
                (snr_pred.squeeze(1) * 20).cpu().numpy()
            )
    return (
        np.concatenate(modulation_predictions),
        np.concatenate(snr_predictions).astype(np.float64, copy=False),
    )


def _evaluate_anomaly_head(model, data_path, device):
    from evaluate_anomaly import (
        _compute_test_metrics,
        _load_scores,
        _threshold_metrics_on_validation,
    )

    validation_data, validation_scores = _load_scores(
        model, "simulated", str(data_path), "val", device
    )
    thresholds = _threshold_metrics_on_validation(
        validation_data["anomaly"], validation_scores
    )
    test_data, test_scores = _load_scores(
        model, "simulated", str(data_path), "test", device
    )
    metrics = _compute_test_metrics(
        test_data,
        test_scores,
        thresholds["max_f1"]["threshold"],
        model.use_anomaly_type,
    )
    metrics["validation_thresholds"] = thresholds
    metrics["table_threshold"] = "max_f1"
    return metrics


def run_folder_name(task, dataset, seed):
    if task == "mod_only":
        dataset_slug = "sim" if dataset == "simulated" else "radioml"
        return f"{task}_{dataset_slug}_s{seed}"
    return f"{task}_s{seed}"


def _build_metrics(run_name, dataset, seed, device, model, checkpoint,
                   data_path, run_dir, batch_size, wall_time_seconds, smoke,
                   effective_config, task):
    from dataset_loader import load_dataset

    test_data = load_dataset(
        "test", normal_only=True, path=str(data_path), dataset=dataset
    )
    known_modulation = test_data["mod"] >= 0
    test_data = {
        key: value[known_modulation] for key, value in test_data.items()
    }
    if model.use_snr:
        mod_pred, snr_pred = _predict_multitask(
            model, test_data, device, batch_size
        )
    else:
        mod_pred = _predict(model, test_data["X"], batch_size, device)
        snr_pred = None
    mod_true = test_data["mod"].astype(np.int64, copy=False)
    snr_true = test_data["snr"].astype(np.float64, copy=False)
    evaluation = _compute_metrics(
        mod_true, mod_pred, snr_true, snr_pred, MODULATIONS
    )

    _, last_checkpoint = load_model_checkpoint(
        run_dir / "last.pt", map_location="cpu"
    )
    history_rows = last_checkpoint.get("history_rows", [])
    if history_rows:
        peak_index = int(np.argmax([
            row["val_mod_acc"] for row in history_rows
        ]))
        peak_epoch = int(history_rows[peak_index]["epoch"])
        peak_accuracy = float(history_rows[peak_index]["val_mod_acc"])
    else:
        peak_epoch = None
        peak_accuracy = None
    best_epoch = int(checkpoint.get("best_epoch", 0))
    selection_rule = (
        ANOMALY_CHECKPOINT_SELECTION_RULE if model.use_anomaly
        else SNR_CHECKPOINT_SELECTION_RULE if model.use_snr
        else CHECKPOINT_SELECTION_RULE
    )
    metrics = {
        "schema_version": 2,
        "task": task,
        "dataset": dataset,
        "seed": seed,
        "run_name": run_name,
        "device": str(device),
        "smoke": bool(smoke),
        "effective_config": effective_config,
        "checkpoint_selection": {
            "rule": selection_rule,
            "best_epoch": best_epoch,
            "best_score": float(checkpoint.get("best_score", 0.0)),
        },
        "checkpoint_selection_rule": selection_rule,
        "validation_modulation_accuracy_peak": {
            "epoch": peak_epoch,
            "accuracy": peak_accuracy,
            "is_best_checkpoint": peak_epoch == best_epoch,
            "note": (
                "Peak modulation-accuracy epoch is the selected best.pt."
                if peak_epoch == best_epoch else
                "Peak modulation-accuracy epoch is not best.pt; no test "
                "evaluation was performed for that epoch."
            ),
        },
        "test_frames": evaluation["test_frames"],
        "modulation": evaluation["modulation"],
        "snr_estimation": evaluation["snr_estimation"],
        "parameter_count": sum(
            parameter.numel() for parameter in model.parameters()
        ),
        "best_epoch": best_epoch,
        "epochs_run": len(history_rows),
        "wall_time_seconds": float(wall_time_seconds),
    }
    if model.use_anomaly:
        metrics["anomaly"] = _evaluate_anomaly_head(
            model, data_path, device
        )
    if not model.use_snr:
        X_test, test_mod, _ = load_test_split(data_path)
        legacy_peak = _validation_accuracy_checkpoint(
            run_dir,
            {
                "epoch": [row["epoch"] for row in history_rows],
                "val_accuracy": [row["val_mod_acc"] for row in history_rows],
            },
            X_test, test_mod, device, batch_size,
        )
        peak = metrics["validation_modulation_accuracy_peak"]
        peak["test_accuracy"] = legacy_peak[
            "test_accuracy_at_max_val_accuracy_epoch"
        ]
        peak["checkpoint"] = legacy_peak["max_accuracy_checkpoint"]
        peak["note"] = legacy_peak["max_accuracy_checkpoint_note"]
    return metrics


def run_experiment(task, dataset, seed, data_dir, out_dir, smoke=False):
    if dataset not in DATASET_FILES:
        raise ValueError(f"Unknown dataset: {dataset}")
    if task not in TASK_SPECS:
        raise ValueError(f"Unknown experiment task: {task}")
    task_spec = TASK_SPECS[task]
    if task_spec["dataset"] is not None and task_spec["dataset"] != dataset:
        raise ValueError(f"Task {task} requires dataset={task_spec['dataset']}")

    base_run_name = run_folder_name(task, dataset, seed)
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
    device = torch.device(
        "cpu" if smoke else ("cuda" if torch.cuda.is_available() else "cpu")
    )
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
        "use_snr": task_spec["use_snr"],
        "use_anomaly": task_spec["use_anomaly"],
        "use_anomaly_type": task_spec["use_anomaly_type"],
        "lambda_snr": task_spec["lambda_snr"],
        "snr_loss_beta": task_spec["snr_loss_beta"],
        "lambda_anom": task_spec["lambda_anom"],
        "lambda_type": task_spec["lambda_type"],
        "checkpoint_selection_rule": (
            ANOMALY_CHECKPOINT_SELECTION_RULE
            if task_spec["use_anomaly"] else
            SNR_CHECKPOINT_SELECTION_RULE if task_spec["use_snr"] else
            CHECKPOINT_SELECTION_RULE
        ),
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
        _smoke_dataset(
            source_path, run_dir / "smoke_dataset.npz",
            include_anomalies=task_spec["use_anomaly"],
        )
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
        "--lambda-snr", str(task_spec["lambda_snr"]),
        "--snr-loss-beta", str(task_spec["snr_loss_beta"]),
    ]
    if task_spec["use_snr"]:
        train_args.append("--use-snr")
    if task_spec["use_anomaly"]:
        train_args.extend(("--use-anomaly", "--use-anomaly-type"))
        train_args.extend((
            "--lambda-anom", str(task_spec["lambda_anom"]),
            "--lambda-type", str(task_spec["lambda_type"]),
        ))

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
        task=task,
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
    parser.add_argument("--task", choices=tuple(TASK_SPECS), required=True)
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
