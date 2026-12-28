import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cfo_compensation import compensate_cfo, estimate_cfo
from model import MultiTaskCNN, checkpoint_payload, load_model_checkpoint
from paper import protocol, suite


@pytest.mark.parametrize("offset", [-.01, -.00437, 0., .00856, .01])
@pytest.mark.parametrize("alphabet", ["QPSK", "QAM16"])
def test_blind_derotation(offset, alphabet):
    rng = np.random.default_rng(2026)
    levels = [-1, 1] if alphabet == "QPSK" else [-3, -1, 1, 3]
    symbols = rng.choice(levels, 128) + 1j * rng.choice(levels, 128)
    z = symbols * np.exp(1j * (0.37 + 2*np.pi*offset*np.arange(128)))
    x = np.stack([z.real, z.imag]).astype("float32")
    corrected = compensate_cfo(x)
    assert estimate_cfo(x) == pytest.approx(offset, abs=2e-4)
    assert corrected.shape == (2, 128) and np.isfinite(corrected).all()
    assert abs(estimate_cfo(corrected)) < 2e-5
    np.testing.assert_allclose(np.sum(corrected**2, axis=0), np.sum(x**2, axis=0), rtol=1e-6)
    np.testing.assert_array_equal(corrected, compensate_cfo(x))


def test_zero_and_batched_cfo():
    x = torch.zeros(3, 2, 128)
    assert torch.equal(compensate_cfo(x), x)
    assert torch.equal(estimate_cfo(x), torch.zeros(3))
    with pytest.raises(ValueError):
        compensate_cfo(x.transpose(1, 2))


def test_fft_checkpoint_and_gradient_isolation(tmp_path):
    model = MultiTaskCNN(use_snr=True, use_anomaly=True, use_anomaly_type=True,
                         use_fft=True, residual=False, cfo_compensate=True).eval()
    x = torch.randn(4, 2, 128)
    y = model(x)
    (y["anomaly_logit"].sum() + y["snr_pred"].sum() + y["type_logits"].sum()).backward()
    assert model.spectrum[0].weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.features.parameters())
    path = tmp_path / "best_model.pt"
    torch.save(checkpoint_payload(model), path)
    restored, _ = load_model_checkpoint(path)
    assert restored.get_config() == model.get_config()
    for key, output in restored.eval()(x).items():
        torch.testing.assert_close(output, y[key])


def fake_data(n=32):
    return dict(X=np.random.default_rng(12).normal(size=(n, 2, 128)).astype("float32"),
                mod=np.arange(n) % 11, snr=np.resize(np.arange(-20,20,2), n),
                anomaly=np.arange(n) % 2, anomaly_type=(np.arange(n) % 2) * (np.arange(n) % 5 + 1))


def test_no_test_access_while_selecting(tmp_path, monkeypatch):
    calls = []
    def load(root, source, split):
        calls.append(split)
        assert split != "test"
        return fake_data()
    monkeypatch.setattr(protocol, "read_split", load)
    parts = protocol.development(tmp_path, "simulated", False)
    assert calls == ["train", "val"]
    folder = tmp_path / "candidate"
    config = suite.settings(2026, 2, "cpu", "simulated", use_anomaly=True)
    best = protocol.fit(folder, config, **parts)
    assert (folder / "history.csv").read_text().count("\n") == 3
    assert not (folder / "test_metrics.json").exists()
    with pytest.raises(FileNotFoundError):
        protocol.evaluate(folder, {}, "cpu")
    protocol.freeze(folder, ["simulated"])
    seen = []
    original = MultiTaskCNN.forward
    def track(self, x):
        assert not self.training and not torch.is_grad_enabled()
        seen.extend(x[:, 0, 0].tolist())
        return original(self, x)
    monkeypatch.setattr(MultiTaskCNN, "forward", track)
    test = fake_data(525)
    results = protocol.evaluate(folder, {"simulated": test}, "cpu")["simulated"]
    assert seen == test["X"][:, 0, 0].tolist()
    assert results["threshold"] == best["threshold"]
    assert np.sum(results["modulation_confusion"]) == 263
    assert np.sum(results["type_confusion"]) == 262
    with pytest.raises(FileExistsError):
        protocol.evaluate(folder, {"simulated": test}, "cpu")
    assert len(seen) == 525
    with (folder / "best_model.pt").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="weights changed"):
        protocol.evaluate(folder, {"simulated": test}, "cpu")


def test_grid_and_paired_selection():
    assert len(set(suite.GRID)) == 12
    assert suite.choose({(.1, .5): [.3, .1, .1], (.5, .25): [.2, .2, .2]}) == (.5, .25)
    runs = suite.plan(set(suite.EXPERIMENTS))
    assert runs["sim_snr"][1] == ["simulated", "radioml"]
    assert runs["radio_snr"][1] == ["radioml", "simulated"]
    assert runs["mixed"][0] == "mixed"
    assert runs["cfo_toggle"][2]["cfo_compensate"]
    assert not runs["plain"][2]["residual"]


def test_end_to_end_validation_only_grid(tmp_path, monkeypatch):
    source = tmp_path / "signal_dataset.npz"
    source.write_bytes(b"fixture")
    accesses = []
    def load(root, src, split):
        accesses.append(split)
        return fake_data()
    monkeypatch.setattr(protocol, "read_split", load)
    monkeypatch.setattr(suite, "GRID", ((.1, .25), (.5, 1.)))
    out = tmp_path / "suite"
    args = SimpleNamespace(data_dir=tmp_path, out_dir=out, experiments=["E1"], seeds=[2026],
                           epochs=1, device="cpu", use_fft=False, cfo_compensate=False,
                           smoke=False, validation_only=True, sweep=True)
    suite.run(args)
    assert accesses == ["train", "val"]
    assert len(list(out.rglob("val_metrics.json"))) == 2
    assert len(list(out.rglob("frozen.json"))) == 1
    assert not list(out.rglob("test*"))
    assert len(json.loads((out / "selection.json").read_text())["grid"]) == 2
    with pytest.raises(FileExistsError):
        suite.run(args)


def test_report_with_disjoint_target_metrics(tmp_path, monkeypatch):
    from paper import report
    # The reporting path must never reopen a dataset or run model inference.
    def forbidden(*args, **kwargs):
        pytest.fail("Attempted to access test frames during reporting")
    monkeypatch.setattr(protocol, "predict", forbidden)
    monkeypatch.setattr(protocol, "load_dataset", forbidden)
    monkeypatch.setattr(report, "figures", lambda *args: None)
    protocol.save(tmp_path / "config.yaml", dict(seeds=[1, 2], experiments=["E3", "E4", "E5"]))
    chosen = {}
    for name, (_, targets, _) in suite.plan({"E3", "E4", "E5"}).items():
        chosen[name] = []
        for seed in (1, 2):
            folder = tmp_path / name / str(seed)
            folder.mkdir(parents=True)
            chosen[name].append(str(folder.relative_to(tmp_path)))
            protocol.save(folder / "test_metrics.json", {
                target: {"accuracy": .1*seed + (.2 if target == "radioml" else 0)
                         + (.03 if name == "all" else 0)} for target in targets})
    protocol.save(tmp_path / "selected.json", chosen)
    report.report(tmp_path)
    rows = json.loads((tmp_path / "summary.json").read_text())
    cross = [row for row in rows if row["experiment"] == "E3"]
    assert [r["mean"] for r in cross] == pytest.approx([.35, .15])
    assert cross[0]["std"] == pytest.approx(.1 / np.sqrt(2))
    ablations = json.loads((tmp_path / "E5_ablation.json").read_text())
    all_heads = next(r for r in ablations if r["model"] == "all")
    assert all_heads["delta_pp_mean"] == pytest.approx(3.)
    assert all_heads["delta_pp_std"] == pytest.approx(0.)


def test_e6_does_not_accept_a_narrower_benchmark(tmp_path):
    path = tmp_path / "narrow.npz"
    np.savez(path, cfo=np.array([0., .001, -.001]), split=np.array([0, 1, 2]))
    with pytest.raises(ValueError, match="E6 requires"):
        suite.true_offsets(path, {})


def test_threshold_is_validation_only_and_type_counts_include_misses():
    from anomaly_metrics import select_threshold_max_f1
    data = fake_data(32)
    logits = np.random.default_rng(11).normal(size=(32,1))
    outputs = (np.zeros((32, 11)), np.zeros((32, 1)), logits, np.zeros((32, 5)))
    val = protocol.metrics(data, outputs, validation=True)
    expected = select_threshold_max_f1(data["anomaly"], torch.sigmoid(torch.tensor(logits)).numpy().ravel())
    assert val["threshold"] == expected["threshold"]
    with pytest.raises(ValueError, match="Frozen validation threshold"):
        protocol.metrics(data, outputs)
    test = protocol.metrics(data, outputs, threshold=1.)
    assert test["tp"] == 0 and test["fn"] == 16
    assert np.sum(test["type_confusion"]) == 16

def test_legacy_modulation_only_wrapper_never_scores_test(tmp_path, monkeypatch):
    from paper.run_experiment import run_experiment
    calls = []
    def load(root, src, split):
        calls.append(split)
        assert split in ("train", "val")
        return fake_data()
    monkeypatch.setattr(protocol, "read_split", load)
    marker = run_experiment("mod_only", "simulated", 2026, tmp_path, tmp_path, epochs=1)
    assert json.loads(marker.read_text())["validation_only"]
    assert calls == ["train", "val"]
    assert not list(marker.parent.glob("test*"))
    assert (marker.parent / "best_model.pt").exists()
    with pytest.raises(ValueError, match="exactly once"):
        protocol.freeze(marker.parent, ["simulated", "simulated"])
