import numpy as np
import pytest

import checks
from rules import decide


def test_normalization_and_window_layout():
    x = np.arange(2 * 513).reshape(2, 513)
    frames, tail = checks.as_windows(x.T)
    assert tail == 1 and frames.shape == (4, 2, 128)
    np.testing.assert_array_equal(frames[2], x[:, 256:384])
    np.testing.assert_allclose((checks.normalize(frames)**2).sum(1).mean(1), 1., rtol=1e-6)
    assert checks.normalize(frames[0]).shape == (2, 128)


@pytest.mark.parametrize("bad", [0., np.nan, np.inf, 1e-5])
def test_invalid_window(bad):
    frames = np.ones((4, 2, 128))
    frames[2] = bad
    with pytest.raises(ValueError) as error:
        checks.normalize(frames)
    assert decide(error=str(error.value))["rule"] == 1


def test_tone_impulses_and_clipping():
    phase = -19 * 2 * np.pi * np.arange(128) / 128
    tone = np.stack((np.cos(phase), np.sin(phase)))
    stats = checks.signal_checks(3*tone)
    assert stats["peak_bin"] == -19
    assert stats["papr_f"] == pytest.approx(128)
    assert stats["kurtosis"] == 0
    spike = np.zeros_like(tone)
    spike[1, 15] = 12.
    assert checks.signal_checks(spike)["kurtosis"] > 100
    clipped = np.clip(tone, -.35, .35)
    assert checks.signal_checks(clipped)["clipping_ratio"] == 1.
    np.testing.assert_allclose(checks.diagnostics([tone, spike])["papr_f"], [128., 1.])


def test_threshold_fit_only_normal_validation(monkeypatch):
    x = np.random.default_rng(26).normal(size=(20, 2, 128))
    def load(split, path):
        assert split == "val"
        return dict(X=x, anomaly=np.arange(20) % 2)
    monkeypatch.setattr(checks, "load_dataset", load)
    report = checks.fit_thresholds("fixture")
    assert report["normal_frames"] == 10 and report["validation_frames"] == 20
    for key in checks.FEATURES:
        assert report["thresholds"][key] == pytest.approx(np.percentile(checks.diagnostics(x[::2])[key], 99))


@pytest.mark.parametrize("name,number", [("jamming_tone", 2), ("clipping", 3), ("impulsive_noise", 4),
                                          ("unknown_ofdm", 5), ("unknown_chirp", 5)])
def test_fault_priority(name, number):
    verdict = decide(modulation="BPSK", anomaly_type=name, confidence=0, tau=.95,
                     checks=dict(peak_bin=2, papr_f=10., kurtosis=5., clipping_ratio=.6))
    assert verdict["rule"] == number
    assert verdict["is_anomaly"] and verdict["effective_modulation"] == "UNKNOWN"
    assert verdict["reason"] and verdict["next_step"]
    assert decide(error="Too short", anomaly_type=name)["rule"] == 1


def test_checks_outrank_lower_model_rules():
    stats = dict(flags={"papr_f": True, "clipping_ratio": True}, peak_bin=3, papr_f=110.)
    assert decide(checks=stats, anomaly_type="unknown_ofdm")["rule"] == 2
    assert decide(confidence=.59, tau=.6, snr_db=20)["status"] == "Needs Review"


@pytest.mark.parametrize("snr,rule", [(-.01, 7), (0, 8), (9.999, 8), (10, 9)])
def test_tier_boundaries(snr, rule):
    verdict = decide(snr_db=snr, confidence=.6, tau=.6, modulation="QPSK")
    assert verdict["rule"] == rule and verdict["effective_modulation"] == "QPSK"
    assert verdict["status"] == ("OK (Low SNR)" if rule == 7 else "OK")
