import json

import numpy as np

from paper.run_experiment import (
    ROOT,
    _smoke_dataset,
    _validation_accuracy_checkpoint,
    run_experiment,
)


def test_smoke_dataset_caps_only_training_frames_and_preserves_holdouts(tmp_path):
    frame_count = 560
    X = np.arange(frame_count * 2 * 128, dtype=np.float32).reshape(
        frame_count, 2, 128
    )
    mod = np.arange(frame_count, dtype=np.int16) % 11
    snr = np.arange(frame_count, dtype=np.int16) % 40 - 20
    split = np.concatenate((
        np.zeros(520, dtype=np.int8),
        np.ones(20, dtype=np.int8),
        np.full(20, 2, dtype=np.int8),
    ))
    source = tmp_path / "source.npz"
    output = tmp_path / "smoke.npz"
    np.savez_compressed(
        source, X=X, mod=mod, snr=snr, split=split,
        anomaly=np.zeros(frame_count, dtype=np.int8),
    )

    _smoke_dataset(source, output)

    with np.load(output) as smoke:
        for split_id, count in ((0, 512), (1, 20), (2, 20)):
            candidates = np.flatnonzero(split == split_id)
            positions = np.linspace(0, len(candidates) - 1, count, dtype=np.int64)
            assert np.array_equal(
                smoke["X"][smoke["split"] == split_id], X[candidates[positions]]
            )


def test_completed_run_is_skipped_before_dataset_access(tmp_path, capsys):
    run_dir = tmp_path / "mod_only_sim_s2026"
    run_dir.mkdir()
    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(json.dumps({
        "completed": True,
        "task": "mod_only",
        "dataset": "simulated",
        "seed": 2026,
        "run_name": "mod_only_sim_s2026",
    }), encoding="utf-8")

    returned_path = run_experiment(
        "mod_only", "simulated", 2026, tmp_path / "missing_data", tmp_path
    )

    assert returned_path == metrics_path
    assert json.loads(metrics_path.read_text(encoding="utf-8"))["completed"]
    assert "Skipping completed run" in capsys.readouterr().out


def test_incomplete_run_is_not_skipped_or_reused(tmp_path):
    run_dir = tmp_path / "mod_only_sim_s2026"
    run_dir.mkdir()
    (run_dir / "metrics.json").write_text(
        json.dumps({"completed": False}), encoding="utf-8"
    )

    try:
        run_experiment(
            "mod_only", "simulated", 2026, tmp_path / "missing_data", tmp_path
        )
    except FileExistsError as error:
        assert "not marked completed" in str(error)
    else:
        raise AssertionError("An incomplete run directory must not be reused")


def test_peak_validation_accuracy_without_saved_checkpoint_is_documented(tmp_path):
    result = _validation_accuracy_checkpoint(
        tmp_path,
        {"epoch": [1, 2], "val_accuracy": [0.6, 0.8]},
        np.empty((0, 2, 128), dtype=np.float32),
        np.empty(0, dtype=np.int64),
        device="cpu",
        batch_size=256,
    )

    assert result["validation_accuracy_max"] == {
        "epoch": 2, "accuracy": 0.8,
    }
    assert result["test_accuracy_at_max_val_accuracy_epoch"] is None
    assert result["max_accuracy_checkpoint"] is None
    assert "No checkpoint was saved" in result["max_accuracy_checkpoint_note"]


def test_output_path_inside_results_is_rejected():
    try:
        run_experiment(
            "mod_only", "simulated", 2026, ROOT / "missing_data",
            ROOT / "results",
        )
    except ValueError as error:
        assert "protected directory" in str(error)
    else:
        raise AssertionError("Protected results output must be rejected")
