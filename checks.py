"""Baseband integrity checks and validation-only reference statistics."""
import argparse
import json
from pathlib import Path

import numpy as np

from dataset_loader import load_dataset

FEATURES = ("papr_f", "kurtosis", "clipping_ratio")
FRAME = 128


def as_windows(samples):
    """Return complete consecutive frames and the number of discarded tail samples."""
    x = np.asarray(samples)
    if x.dtype.kind not in "fiu":
        raise ValueError("Use real numeric I and Q channels.")
    if x.ndim == 2 and 2 in x.shape:
        if x.shape[0] != 2:
            x = x.T
        n = x.shape[1]
        if n < FRAME:
            raise ValueError("At least 128 complex samples are required.")
        if not np.isfinite(x).all():
            raise ValueError("Recording contains NaN or infinity.")
        return x[:, :n//FRAME*FRAME].reshape(2, -1, FRAME).transpose(1, 0, 2), n % FRAME
    if x.ndim == 3 and x.shape[1:] == (2, FRAME) and len(x):
        return x, 0
    raise ValueError("Expected (2,N), (N,2) or (W,2,128) real I/Q samples.")


def normalize(frames):
    """Reject the whole capture on a bad window to preserve temporal alignment."""
    x = np.asarray(frames, dtype=np.float64)
    if x.ndim not in (2, 3) or x.shape[-2:] != (2, FRAME) or not x.size:
        raise ValueError("Expected complete 128-sample I/Q windows.")
    if not np.isfinite(x).all():
        raise ValueError("Recording contains NaN or infinity.")
    with np.errstate(over="ignore"):
        power = np.square(x).sum(axis=-2).mean(axis=-1)
    if not np.isfinite(power).all() or np.any(power <= 1e-6):
        raise ValueError("Window has zero, insufficient or out-of-range average power (minimum > 1e-6).")
    return (x / np.sqrt(power)[..., None, None]).astype(np.float32)


def fft_power(frames):
    z = frames[..., 0, :] + 1j * frames[..., 1, :]
    return np.abs(np.fft.fftshift(np.fft.fft(z, axis=-1), axes=-1) / FRAME)**2


def diagnostics(frames):
    """Per-frame linear spectral PAPR, excess envelope kurtosis and rail occupancy."""
    x = normalize(frames).astype(float)
    power = fft_power(x)
    amplitude = np.hypot(x[..., 0, :], x[..., 1, :])
    centered = amplitude - amplitude.mean(axis=-1, keepdims=True)
    variance = np.mean(centered**2, axis=-1)
    # A constant envelope has no defined kurtosis. Use zero as a neutral sentinel.
    kurt = np.divide(np.mean(centered**4, axis=-1), variance**2,
                     out=np.full_like(variance, 3.), where=variance > 1e-12) - 3
    peak = np.abs(x).max(axis=-2)
    return dict(papr_f=power.max(axis=-1) / power.mean(axis=-1),
                peak_bin=power.argmax(axis=-1) - FRAME//2, kurtosis=kurt,
                clipping_ratio=(peak >= .99 * peak.max(axis=-1, keepdims=True)).mean(axis=-1))


def signal_checks(frames, thresholds=None):
    stats = diagnostics(frames)
    values = {k: float(np.median(stats[k])) for k in FEATURES}
    peak_bin = int(fft_power(normalize(frames).reshape(-1, 2, FRAME)).mean(0).argmax()) - FRAME//2
    return dict(**values, peak_bin=peak_bin, peak_frequency=peak_bin/FRAME,
                thresholds=thresholds, flags={k: bool(thresholds and values[k] > thresholds[k])
                                               for k in FEATURES})


def fit_thresholds(data_path):
    validation = load_dataset("val", path=data_path)
    normal = validation["anomaly"] == 0
    stats = diagnostics(validation["X"][normal])
    return dict(split="val", percentile=99, validation_frames=len(normal), normal_frames=int(normal.sum()),
                thresholds={k: float(np.percentile(stats[k], 99)) for k in FEATURES})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--calibration-dir", type=Path, default=Path("results_paper/_smoke/phase3"))
    args = parser.parse_args()
    from paper.protocol import digest
    source = args.data_dir / "signal_dataset.npz"
    configs = list(args.calibration_dir.rglob("calibration_config.json"))
    if not configs:
        parser.error("No calibration_config.json under --calibration-dir")
    fingerprint = digest(source)
    if any(json.loads(p.read_text())["archive_sha256"] != fingerprint for p in configs):
        parser.error("Archive differs from calibration source")
    result = dict(fit_thresholds(source), archive_sha256=fingerprint)
    for cfg in configs:
        dest = cfg.with_name("check_thresholds.json")
        dest.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
        print(dest)
    print(result)


if __name__ == "__main__":
    main()
