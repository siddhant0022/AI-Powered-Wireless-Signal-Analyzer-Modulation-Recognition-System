from unittest.mock import Mock

import numpy as np

import train
from model import load_model_checkpoint as load_checkpoint


def test_reloaded_model_is_moved_to_prediction_device(tmp_path, monkeypatch):
    rng = np.random.default_rng(2026)
    frame_count = 220
    snr = np.resize(np.array([-20, -10, 0, 10, 18], dtype=np.int16), frame_count)
    split = np.concatenate((
        np.zeros(154, dtype=np.int8),
        np.ones(33, dtype=np.int8),
        np.full(33, 2, dtype=np.int8),
    ))
    data_path = tmp_path / "device_test.npz"
    np.savez_compressed(
        data_path,
        X=rng.standard_normal((frame_count, 2, 128), dtype=np.float32),
        mod=(np.arange(frame_count) % 11).astype(np.int16),
        snr=snr,
        split=split,
        anomaly=np.zeros(frame_count, dtype=np.int8),
    )

    def load_with_unmoved_model(path, map_location="cpu"):
        model, checkpoint = load_checkpoint(path, map_location=map_location)
        model.prediction_device = Mock(name="checkpoint_device")
        original_to = model.to

        def track_device(*args, **kwargs):
            moved_model = original_to(*args, **kwargs)
            model.prediction_device = str(args[0] if args else kwargs["device"])
            return moved_model

        model.to = track_device
        return model, checkpoint

    original_predict = train._predict

    def predict_with_device_check(model, X, batch_size, device):
        assert model.prediction_device == str(device)
        return original_predict(model, X, batch_size, device)

    monkeypatch.setattr(train, "load_model_checkpoint", load_with_unmoved_model)
    monkeypatch.setattr(train, "_predict", predict_with_device_check)

    train.main([
        "--dataset", "simulated",
        "--data", str(data_path),
        "--out-dir", str(tmp_path),
        "--run-name", "prediction-device",
        "--epochs", "1",
        "--batch-size", "64",
        "--device", "cpu",
        "--seed", "2026",
    ])
