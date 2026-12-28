"""Legacy validation-only presets. Use paper.suite for frozen evaluation."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset_loader import DATASET_FILES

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
    eligible_train = np.flatnonzero((split == 0) & eligible)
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

    # Legacy fixture helper only. Keep every validation and test row unchanged.
    keep = split != 0
    keep[select_indices(eligible_train, training_frames)] = True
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
    # Historical API only. No alternate checkpoint is loaded or scored.
    val_path = run_dir / "val_metrics.json"
    checkpoint_path = run_dir / "best_model.pt"
    if not (val_path.is_file() and checkpoint_path.is_file() and
            json.loads(val_path.read_text())["epoch"] == max_epoch):
        checkpoint_path = None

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
            "only the validation-selected epoch is retained."
        ),
    }
    return result


def run_folder_name(task, dataset, seed):
    if task == "mod_only":
        dataset_slug = "sim" if dataset == "simulated" else "radioml"
        return f"{task}_{dataset_slug}_s{seed}"
    return f"{task}_s{seed}"


def run_experiment(task, dataset, seed, data_dir, out_dir, smoke=False,
                   epochs=None, use_fft=False, cfo_compensate=False):
    if epochs is None:
        epochs = 2 if smoke else 60
    if epochs < 1:
        raise ValueError("epochs must be positive")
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
            if saved_metrics.get("validation_only"):
                saved = json.loads((run_dir / "config.yaml").read_text())
                if (saved["epochs"], saved["use_fft"], saved["cfo_compensate"]) != (
                    epochs, use_fft, cfo_compensate
                ):
                    raise ValueError("Existing configuration differs, choose a fresh output root")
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

    from paper.protocol import development, fit, save
    from paper.suite import settings
    parts = development(data_dir, dataset, smoke)
    config = settings(seed, epochs, "cpu" if smoke or not torch.cuda.is_available() else "cuda",
                      dataset, use_fft=use_fft, cfo_compensate=cfo_compensate,
                      smoke=smoke, **task_spec_for_fit(task_spec))
    best = fit(run_dir, config, **parts)
    save(metrics_path, dict(completed=True, task=task, dataset=dataset, seed=seed,
                            validation_only=True, best_epoch=best["epoch"], score=best["score"]))
    return metrics_path


def task_spec_for_fit(spec):
    return {k: spec[k] for k in ("use_snr", "use_anomaly", "lambda_snr",
                                 "lambda_anom", "snr_loss_beta")}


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
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--use-fft", action="store_true")
    parser.add_argument("--cfo-compensate", action="store_true")
    args = parser.parse_args(argv)
    return run_experiment(
        args.task, args.dataset, args.seed, args.data_dir, args.out_dir,
        smoke=args.smoke, epochs=args.epochs, use_fft=args.use_fft,
        cfo_compensate=args.cfo_compensate,
    )


if __name__ == "__main__":
    main()
