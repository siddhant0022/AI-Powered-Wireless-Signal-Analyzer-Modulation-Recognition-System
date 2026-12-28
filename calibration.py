"""Frozen MultiTaskCNN calibration and single-recording uncertainty inference."""
from contextlib import contextmanager
import threading

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
import torch
from torch import nn

from model import unpack_model_output

TAUS = np.arange(10, 96) / 100.
WINDOWS = (1, 4, 8, 16)
_LOCK = threading.RLock()


def _labels(logits, labels):
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels)
    if (z.ndim != 2 or not len(z) or not np.isfinite(z).all() or
            y.shape != (len(z),) or not np.issubdtype(y.dtype, np.integer)
            or np.any((y < 0) | (y >= z.shape[1]))):
        raise ValueError("Expected finite (N,K) logits and N valid class IDs")
    return z, y


def fit_temperature(logits, labels):
    """Optimize validation NLL over log T. Include T=1 for flat objectives."""
    z, y = _labels(logits, labels)

    def nll(log_t):
        logp = log_softmax(z / np.exp(log_t), axis=1)
        return -logp[np.arange(len(y)), y].mean()

    limit = np.log(100.)
    result = minimize_scalar(nll, bounds=(-limit, limit), method="bounded")
    if not result.success:
        raise RuntimeError(result.message)
    return float(np.exp(min([0., result.x, -limit, limit], key=nll)))


def calibration_metrics(probabilities, labels, bins=15):
    """Top-label ECE, summed multiclass Brier score and mean NLL in nats."""
    p, y = _labels(probabilities, labels)
    if bins < 1 or (p < 0).any() or not np.allclose(p.sum(1), 1., atol=1e-6):
        raise ValueError("Expected normalized class probabilities and positive bin count")
    confidence = p.max(1)
    correct = p.argmax(1) == y
    ids = np.minimum((confidence * bins).astype(int), bins - 1)
    histogram = []
    ece = 0.
    for i in range(bins):
        mask = ids == i
        n = int(mask.sum())
        conf = float(confidence[mask].mean()) if n else None
        acc = float(correct[mask].mean()) if n else None
        if n:
            ece += n * abs(acc - conf) / len(y)
        histogram.append(dict(bin=i, n=n, confidence=conf, accuracy=acc))
    target = np.eye(p.shape[1])[y]
    return dict(n=len(y), ece=ece, bins=histogram,
                brier=float(np.square(p - target).sum(1).mean()),
                nll=float(-np.log(p[np.arange(len(y)), y].clip(np.finfo(float).tiny)).mean()))


@contextmanager
def _dropout_only(model, device, seed):
    # Restore caller state, including RNGs. Serialize access to mutable module modes.
    devices = [device.index] if device.type == "cuda" else []
    with _LOCK, torch.random.fork_rng(devices=devices):
        modes = [(m, m.training) for m in model.modules()]
        try:
            model.eval()
            torch.random.default_generator.manual_seed(seed)
            if devices:
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(seed)
            for m, _ in modes:
                if isinstance(m, nn.Dropout):
                    m.train()
            yield
        finally:
            for m, mode in modes:
                m.training = mode


@torch.inference_mode()
def sample_frames(model, frames, *, passes=20, seed=2026, batch_size=256):
    """One traversal. Cache deterministic features and resample every stochastic layer."""
    x = torch.as_tensor(frames, dtype=torch.float32)
    if x.ndim == 2:
        x = x.unsqueeze(0)
    if (x.ndim != 3 or tuple(x.shape[1:]) != (2, 128) or not len(x)
            or not torch.isfinite(x).all() or passes < 2 or batch_size < 1):
        raise ValueError("Expected finite (N,2,128) frames, at least two draws and a positive batch size")
    if not (model.use_snr and model.use_anomaly and model.use_anomaly_type):
        raise ValueError("Calibration requires all heads")
    device = next(model.parameters()).device
    batches = []
    with _dropout_only(model, device, seed):
        for batch in x.split(batch_size):
            emb, spectral = model.encode(batch.to(device))
            # Eval-mode dropout is identity. Avoid an extra stochastic sample.
            logits = model.modulation_head(emb)
            draws = [unpack_model_output(model.heads(emb, spectral)) for _ in range(passes)]
            mod, snr, anomaly, types = (torch.stack(col, dim=1) for col in zip(*draws))
            batches.append(dict(logits=logits, draws=mod, snr_db=snr.squeeze(-1) * 20.,
                                anomaly=torch.sigmoid(anomaly).mean(1).squeeze(-1),
                                type_probs=types.softmax(-1).mean(1)))
    return {k: torch.cat([b[k] for b in batches]).cpu().numpy() for k in batches[0]}


def snr_confidence(sigma_db, alpha_s):
    return 1. / (1. + sigma_db / alpha_s)


def summarize_draws(samples, temperature, alpha_s):
    """Average probabilities, not logits. alpha_s and population sigma are in dB."""
    if not np.isfinite([temperature, alpha_s]).all() or min(temperature, alpha_s) <= 0:
        raise ValueError("Temperature and alpha_s must be positive and finite")
    p = softmax(samples["draws"].astype(float) / temperature, axis=-1).mean(1)
    snr = samples["snr_db"].astype(float)
    sigma = snr.std(1, ddof=0)
    c_mod = p.max(1)
    c_snr = snr_confidence(sigma, alpha_s)
    return dict(probabilities=p, modulation=p.argmax(1), snr_mean_db=snr.mean(1),
                snr_std_db=sigma, c_mod=c_mod, c_snr=c_snr, confidence=c_mod*c_snr,
                anomaly_probability=samples["anomaly"], type_probabilities=samples["type_probs"])


def predict_frames(model, frames, config):
    """Batched API. Pass the JSON-decoded calibration_config and matching frozen model."""
    samples = sample_frames(model, frames, passes=config["passes"], seed=config["seed"],
                            batch_size=config["batch_size"])
    result = summarize_draws(samples, config["T_star"], config["alpha_s"])
    result["needs_review"] = result["confidence"] < config["tau_star"]
    result["anomaly"] = result["anomaly_probability"] >= config["binary_anom_threshold"]
    return result


def selective_curve(confidence, correct, thresholds=TAUS):
    """Inputs must contain only eligible, known normal modulation frames."""
    c, hits = np.asarray(confidence), np.asarray(correct, dtype=bool)
    if c.ndim != 1 or not len(c) or hits.shape != c.shape or not np.isfinite(c).all():
        raise ValueError("Expected matching finite non-empty frame vectors")
    rows = []
    for tau in thresholds:
        accepted = c >= tau
        n = int(accepted.sum())
        rows.append(dict(tau=float(tau), n=n, coverage=n / len(c),
                         accuracy=float(hits[accepted].mean()) if n else None))
    return rows


def select_threshold(confidence, correct, target=.9):
    """Maximum validation coverage. If infeasible, use the strictest grid point and flag it."""
    if not 0 < target <= 1:
        raise ValueError("Target must lie in (0,1]")
    grid = selective_curve(confidence, correct)
    feasible = [row for row in grid if row["n"] and row["accuracy"] >= target]
    winner = max(feasible, key=lambda row: row["coverage"]) if feasible else grid[-1]
    return dict(winner, target_met=bool(feasible))


def aggregate_windows(probabilities, snr_db, window_size):
    """Average non-overlapping consecutive groups within a single recording."""
    p = np.asarray(probabilities, dtype=float)
    s = np.asarray(snr_db, dtype=float)
    if (not isinstance(window_size, (int, np.integer)) or window_size < 1 or p.ndim != 2 or not len(p) or len(p) % window_size
            or s.shape != (len(p),) or not np.isfinite(p).all() or not np.isfinite(s).all()):
        raise ValueError("Supply complete groups of consecutive windows from one recording")
    return (p.reshape(-1, window_size, p.shape[1]).mean(1),
            s.reshape(-1, window_size).mean(1))


if __name__ == "__main__":
    from paper.calibrate import main
    main()
