import json

from paper.make_tables import load_metrics


def test_load_metrics_normalizes_v1_fields(tmp_path):
    path = tmp_path / "v1_metrics.json"
    path.write_text(json.dumps({
        "task": "mod_only",
        "dataset": "simulated",
        "seed": 2026,
        "checkpoint_selection_rule": "lowest validation loss",
        "best_epoch": 4,
        "validation_accuracy_max": {"epoch": 3, "accuracy": 0.75},
        "test_accuracy_at_max_val_accuracy_epoch": 0.72,
        "snr_estimation": None,
    }), encoding="utf-8")

    metrics = load_metrics(path)

    assert metrics["schema_version"] == 2
    assert metrics["checkpoint_selection"] == {
        "rule": "lowest validation loss",
        "best_epoch": 4,
        "best_score": None,
    }
    assert metrics["validation_modulation_accuracy_peak"] == {
        "epoch": 3,
        "accuracy": 0.75,
        "is_best_checkpoint": False,
        "test_accuracy": 0.72,
        "note": None,
    }
    assert metrics["snr_estimation"] is None
    assert "checkpoint_selection_rule" not in metrics
    assert "validation_accuracy_max" not in metrics


def test_load_metrics_preserves_v2_structure(tmp_path):
    path = tmp_path / "v2_metrics.json"
    path.write_text(json.dumps({
        "schema_version": 2,
        "task": "sim_snr_only",
        "checkpoint_selection": {
            "rule": "combined validation score",
            "best_epoch": 2,
            "best_score": 0.4,
        },
        "validation_modulation_accuracy_peak": {
            "epoch": 3,
            "accuracy": 0.8,
            "is_best_checkpoint": False,
            "note": "Peak epoch is not best.pt.",
        },
        "snr_estimation": {"overall": {"mae_db": 4.0}},
    }), encoding="utf-8")

    metrics = load_metrics(path)

    assert metrics["schema_version"] == 2
    assert metrics["checkpoint_selection"]["best_epoch"] == 2
    assert metrics["validation_modulation_accuracy_peak"]["epoch"] == 3
    assert metrics["snr_estimation"]["overall"]["mae_db"] == 4.0
