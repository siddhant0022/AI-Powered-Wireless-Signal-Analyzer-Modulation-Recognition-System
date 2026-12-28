import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from calibration import (aggregate_windows, calibration_metrics, fit_temperature,
                         predict_frames, sample_frames, select_threshold, summarize_draws)
from model import MultiTaskCNN, checkpoint_payload, load_model_checkpoint
from paper import calibrate
from paper.protocol import digest, save
from paper.suite import plan


def model_for_test(**options):
    torch.manual_seed(26)
    return MultiTaskCNN(use_snr=True, use_anomaly=True, use_anomaly_type=True,
                        widths=(4, 8, 12), **options)


def test_positive_temperature_improves_nll():
    logits = np.tile([9., 0.], (100, 1))
    labels = np.arange(100) < 20
    t = fit_temperature(logits, labels.astype(int))
    assert t == pytest.approx(9 / np.log(4), rel=1e-4)
    def nll(temp):
        return np.logaddexp(9/temp, 0) - .8*9/temp
    assert t > 0 and nll(t) < nll(1.)
    assert fit_temperature(np.zeros((2, 2)), np.array([0, 1])) == 1.
    with pytest.raises(ValueError):
        fit_temperature(logits[:2], np.array([-1, 1]))


def test_ece_boundary_bins_and_brier():
    scores = calibration_metrics([[1., 0.], [.5, .5]], [0, 1])
    assert len(scores["bins"]) == 15 and scores["bins"][-1]["n"] == 1
    assert scores["ece"] == pytest.approx(.25)
    assert scores["brier"] == pytest.approx(.25)
    assert scores["nll"] == pytest.approx(np.log(2)/2)
    assert sum(b["n"] for b in scores["bins"]) == 2


@pytest.mark.parametrize("fft", [False, True])
def test_dropout_bn_and_serialized_inference(tmp_path, fft):
    model = model_for_test(use_fft=fft).train()
    bn = next(m for m in model.modules() if isinstance(m, nn.BatchNorm1d))
    before = bn.running_mean.clone()
    calls = []
    hook = model.shared[2].register_forward_pre_hook(
        lambda layer, args: calls.append((layer.training, bn.training, torch.is_grad_enabled())))
    frames = torch.randn(5, 2, 128)
    state = torch.random.get_rng_state()
    config = dict(T_star=1.7, tau_star=.25, alpha_s=5., binary_anom_threshold=.48,
                  seed=42, passes=20, batch_size=32)
    first = predict_frames(model, frames, config)
    hook.remove()
    assert calls == [(True, False, False)] * 20
    assert torch.equal(bn.running_mean, before)
    assert torch.equal(torch.random.get_rng_state(), state)
    assert model.training and bn.training
    assert np.all(first["snr_std_db"] > 0)
    assert np.all((first["confidence"] > 0) & (first["confidence"] <= 1))
    assert first["type_probabilities"].shape == (5, 5)
    np.testing.assert_allclose(first["probabilities"].sum(1), 1.)
    path = tmp_path / "calibration_config.json"
    save(path, config)
    weights = tmp_path / "best_model.pt"
    torch.save(checkpoint_payload(model), weights)
    reloaded, _ = load_model_checkpoint(weights)
    repeated = predict_frames(reloaded.eval(), frames, json.loads(path.read_text()))
    for key in first:
        np.testing.assert_array_equal(first[key], repeated[key])


def test_mc_probability_average_and_snr_units():
    model = model_for_test()
    with torch.no_grad():
        model.snr_head[-1].weight.zero_()
        model.snr_head[-1].bias.fill_(.5)
    batch = sample_frames(model, np.zeros((2, 128)), passes=2)
    np.testing.assert_allclose(batch["snr_db"], [[10., 10.]])
    batch["draws"] = np.array([[[6., 0.], [0., 0.]]])
    batch["snr_db"] = np.array([[5., 15.]])
    out = summarize_draws(batch, 2., 5.)
    expected = (.5 + 1/(1+np.exp(-3))) / 2
    assert out["confidence"][0] == pytest.approx(expected / 2)
    assert out["snr_std_db"][0] == 5 and out["snr_mean_db"][0] == 10


def test_threshold_coverage_and_infeasible_target():
    choice = select_threshold([.11, .4, .5, .9], [False, True, True, True])
    assert choice["tau"] == .12 and choice["coverage"] == .75 and choice["target_met"]
    choice = select_threshold([.099, .09], [True, True])
    assert not choice["target_met"] and choice["tau"] == .95 and choice["accuracy"] is None


@pytest.mark.parametrize("w", [1, 4, 8, 16])
def test_consecutive_windows(w):
    p = np.eye(11)[np.arange(32) % 11]
    mu = np.arange(32)
    probs, means = aggregate_windows(p, mu, w)
    assert probs.shape == (32//w, 11) and means.shape == (32//w,)
    np.testing.assert_allclose(probs[0], p[:w].mean(0))
    assert means[-1] == mu[-w:].mean()
    with pytest.raises(ValueError):
        aggregate_windows(p[:-1], mu[:-1], 16)


def test_proxy_never_mixes_modulation_or_snr():
    labels = np.tile([0, 1], 32)
    data = dict(snr=np.tile([-6, -6, 8, 8], 16), mod=labels, anomaly=np.zeros(64))
    preds = dict(probabilities=np.eye(11)[labels], snr_mean_db=data["snr"])
    rows = calibrate.window_proxy(data, preds)
    assert len(rows) == 8
    assert all(r["accuracy"] == 1 and r["snr_mae_db"] == 0 and r["frames"] == 32 for r in rows)


def test_phase3_freezes_before_test_and_refuses_reuse(tmp_path, monkeypatch):
    base, out = tmp_path / "phase2", tmp_path / "phase3"
    source = base / "all"
    source.mkdir(parents=True)
    model = model_for_test()
    path = source / "best_model.pt"
    torch.save(checkpoint_payload(model, epoch=2, threshold=.37), path)
    save(source / "frozen.json", dict(targets=["simulated"], sha256=digest(path), epoch=2, threshold=.37))
    archive = tmp_path / "signal_dataset.npz"
    archive.write_bytes(b"fixture")
    save(base / "config.yaml", dict(seeds=[2026], smoke=True, archives_sha256={"simulated":digest(archive)}))
    save(base / "selected.json", dict(all=["all"]))
    args = SimpleNamespace(phase2_dir=base, out_dir=out, seeds=[2026], data_dir=tmp_path,
                           target=.9, alpha_s=5., device="cpu")
    calls = []
    folder = out / "s2026"
    def load(root, source, split):
        calls.append(split)
        if split == "test":
            assert (folder / "calibration_config.json").exists()
            assert (folder / "val_metrics.json").exists()
        return dict(X=np.random.default_rng(2026).normal(size=(60,2,128)), mod=np.repeat([0,1,2,-1],[16,16,16,12]),
                    snr=np.repeat([-4,4,12,-8],[16,16,16,12]), anomaly=np.repeat([0,1],[48,12]))
    monkeypatch.setattr(calibrate, "read_split", load)
    calibrate.run(args)
    assert calls == ["val", "test"]
    cfg = calibrate.read(folder / "calibration_config.json")
    assert cfg["binary_anom_threshold"] == .37
    test = calibrate.read(folder / "test_metrics.json")
    assert test["before"]["n"] == 48 and test["routing"][-1]["frames"] == 12
    assert len(test["window_proxy"]) == 12 and len(test["curve"]) == 86
    assert len(list(folder.glob("*.png"))) == 3
    with pytest.raises(FileExistsError):
        calibrate.score_once(folder, model, digest(folder / "calibration_config.json"), {})
    with pytest.raises(FileExistsError):
        calibrate.run(args)
    assert calls == ["val", "test"]


def test_e5_isolated_iq_and_legacy_fft():
    options = plan({"E5"})["grad_only"][2]
    assert options["isolate_aux"] and not options.get("use_fft", False)
    model = model_for_test(isolate_aux=True)
    outputs = model(torch.randn(3, 2, 128))
    outputs["snr_pred"].sum().backward()
    assert model.spectrum is None and all(p.grad is None for p in model.features.parameters())
    assert model_for_test(use_fft=True).isolate_aux
