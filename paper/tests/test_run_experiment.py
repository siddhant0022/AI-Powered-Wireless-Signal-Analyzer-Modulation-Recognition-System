import json

import numpy as np

from paper.run_experiment import (
    TASK_SPECS,
    ROOT,
    _smoke_dataset,
    _validation_accuracy_checkpoint,
    run_experiment,
    run_folder_name,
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


def test_anomaly_smoke_sample_retains_labels_and_both_classes(tmp_path):
    frame_count = 240
    split = np.repeat(np.arange(3, dtype=np.int8), 80)
    anomaly = np.tile(np.repeat([0, 1], 40).astype(np.int8), 3)
    mod = np.arange(frame_count, dtype=np.int16) % 11
    mod[anomaly == 1] = -1
    anomaly_type = np.zeros(frame_count, dtype=np.int8)
    anomaly_type[anomaly == 1] = np.arange(np.count_nonzero(anomaly)) % 5 + 1
    source = tmp_path / "source_anomaly.npz"
    output = tmp_path / "smoke_anomaly.npz"
    np.savez_compressed(
        source,
        X=np.zeros((frame_count, 2, 128), dtype=np.float32),
        mod=mod,
        snr=np.resize(np.arange(-20, 20, 2), frame_count),
        split=split,
        channel=np.zeros(frame_count, dtype=np.int8),
        anomaly=anomaly,
        anomaly_type=anomaly_type,
        quality=np.zeros(frame_count, dtype=np.int8),
    )

    _smoke_dataset(
        source, output, training_frames=80, include_anomalies=True
    )

    with np.load(output) as smoke:
        assert {"channel", "anomaly_type", "quality"}.issubset(smoke.files)
        for split_id in range(3):
            in_split = smoke["split"] == split_id
            assert in_split.sum() == 80
            assert set(smoke["anomaly"][in_split].tolist()) == {0, 1}
            assert np.any(smoke["mod"][in_split] >= 0)
            assert np.any(smoke["mod"][in_split] == -1)


def test_task_specs_encode_requested_tuned_weights():
    assert TASK_SPECS["radioml_snr"]["lambda_snr"] == 5.0
    assert TASK_SPECS["radioml_snr"]["snr_loss_beta"] == 0.1
    assert TASK_SPECS["sim_snr_only"]["lambda_snr"] == 5.0
    assert TASK_SPECS["sim_snr_only"]["snr_loss_beta"] == 0.1
    assert TASK_SPECS["sim_all_tuned"]["lambda_snr"] == 5.0
    assert TASK_SPECS["sim_all_tuned"]["snr_loss_beta"] == 0.1
    assert TASK_SPECS["sim_all_tuned"]["use_anomaly_type"] is True
    assert {
        TASK_SPECS[f"sim_snr_lambda_{value}"]["lambda_snr"]
        for value in ("0p5", "1", "2")
    } == {0.5, 1.0, 2.0}


def test_task_folder_names_do_not_duplicate_dataset_suffix():
    assert run_folder_name("sim_snr_lambda_0p5", "simulated", 2026) == (
        "sim_snr_lambda_0p5_s2026"
    )
    assert run_folder_name("radioml_snr", "radioml", 2026) == (
        "radioml_snr_s2026"
    )
    assert run_folder_name("mod_only", "simulated", 2026) == (
        "mod_only_sim_s2026"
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


def test_completed_v1_run_is_skipped_without_effective_config(tmp_path, capsys):
    run_dir = tmp_path / "mod_only_sim_s2026"
    run_dir.mkdir()
    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(json.dumps({
        "task": "mod_only",
        "dataset": "simulated",
        "seed": 2026,
        "completed": True,
        "checkpoint_selection_rule": "lowest validation modulation cross-entropy loss",
        "validation_accuracy_max": {"epoch": 5, "accuracy": 0.81},
        "snr_estimation": None,
    }), encoding="utf-8")

    returned_path = run_experiment(
        "mod_only", "simulated", 2026, tmp_path / "missing_data", tmp_path
    )

    assert returned_path == metrics_path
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
