"""Checkpoint resolution, capture processing and model inference."""
import hashlib
import json
import logging
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from calibration import aggregate_windows, predict_frames, snr_confidence
from cfo_compensation import compensate_cfo
from checks import as_windows, fft_power, normalize, signal_checks
from dataset_loader import ANOMALY_TYPES, MODULATIONS, QUALITY_NAMES
from model import MultiTaskCNN, load_model_checkpoint, quality_from_snr
from rules import decide

ROOT = Path(__file__).resolve().parents[1]
MAX_WINDOWS = 1024
LOG = logging.getLogger(__name__)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def candidates(root):
    explicit = os.getenv("SIGNAL_CHECKPOINT")
    configs = {}
    for path in sorted(root.rglob("calibration_config.json")):
        cfg = read(path)
        configs[cfg["checkpoint_sha256"]] = (cfg, path)
    paths = [Path(explicit)] if explicit else sorted(root.rglob("best_model.pt"))
    found = []
    for path in paths:
        folder = path.parent
        if not explicit and not (folder / "frozen.json").is_file():
            continue
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if not explicit and read(folder / "frozen.json")["sha256"] != sha:
            LOG.warning("Ignoring inconsistent frozen weights at %s", path)
            continue
        cfg, cfg_path = configs.get(sha, (None, None))
        spec = read(folder / "config.yaml") if (folder / "config.yaml").exists() else {}
        if not explicit and not spec.get("use_anomaly"):
            continue
        smoke = bool((cfg or spec).get("smoke", "_smoke" in path.parts))
        reference = "all" in path.parts
        score_path = folder / "val_metrics.json"
        score = read(score_path)["score"] if score_path.exists() else 0.
        found.append(((not smoke, bool(cfg), reference, score), path, cfg, cfg_path, smoke))
    return sorted(found, key=lambda item: item[0], reverse=True)


class Analyzer:
    def __init__(self, root=ROOT / "results_paper", device=None):
        self.device = device or os.getenv("SIGNAL_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        self.thresholds = None
        self.path = None
        self.epochs = self.epoch = self.seed = self.checks_source = None
        self.calibration_path = None
        self.cfg = dict(T_star=1., tau_star=1., alpha_s=5., passes=20, seed=2026, batch_size=256,
                        binary_anom_threshold=1., validation_target_met=False)
        self.mode = "initialized"
        for _, path, cfg, cfg_path, smoke in candidates(Path(root)):
            model, saved = load_model_checkpoint(path)
            if not (model.use_anomaly and model.use_anomaly_type and model.use_snr):
                continue
            self.path = str(path)
            spec = read(path.with_name("config.yaml")) if path.with_name("config.yaml").exists() else {}
            self.epochs = spec.get("epochs")
            self.epoch = saved.get("epoch")
            self.seed = spec.get("seed")
            self.mode = "smoke" if smoke else "trained"
            if cfg:
                self.cfg.update(cfg)
                self.calibration_path = str(cfg_path)
                ref = cfg_path.with_name("check_thresholds.json")
                if ref.is_file():
                    record = read(ref)
                    if record["archive_sha256"] == cfg["archive_sha256"]:
                        self.thresholds = record["thresholds"]
                        self.checks_source = "original"
            elif saved.get("threshold") is not None:
                self.cfg["binary_anom_threshold"] = saved["threshold"]
            break
        else:
            if os.getenv("SIGNAL_CHECKPOINT"):
                raise ValueError("SIGNAL_CHECKPOINT must specify a compatible all-heads checkpoint")
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(2026)
                model = MultiTaskCNN(use_snr=True, use_anomaly=True, use_anomaly_type=True)
        self.model = model.to(self.device).eval().requires_grad_(False)

    def health(self):
        return dict(status="ok", device=self.device, checkpoint=self.path, model_mode=self.mode,
                    training_epochs=self.epochs, selected_epoch=self.epoch, seed=self.seed,
                    checks_source=self.checks_source,
                    calibrated=bool(self.calibration_path), calibration_path=self.calibration_path,
                    validation_target_met=self.cfg["validation_target_met"],
                    checks_calibrated=self.thresholds is not None,
                    native_cfo=self.model.cfo_compensate)

    def analyze(self, samples, cfo_compensate=False, mc_passes=20):
        started = perf_counter()
        raw, tail = as_windows(samples)
        w = len(raw)
        if w > MAX_WINDOWS:
            raise ValueError(f"Supply at most {MAX_WINDOWS} windows per request.")
        x = normalize(raw)
        checks = signal_checks(raw, self.thresholds)
        # Checkpoint-native correction occurs inside encode. Never correct twice.
        extra_cfo = cfo_compensate and not self.model.cfo_compensate
        pred = predict_frames(self.model, compensate_cfo(x) if extra_cfo else x,
                              dict(self.cfg, passes=mc_passes))
        probs, mean = aggregate_windows(pred["probabilities"], pred["snr_mean_db"], w)
        p = probs[0]
        mu = float(mean[0])
        # Total variance across windows and dropout draws, in dB².
        sigma = float(np.sqrt(np.mean(pred["snr_std_db"]**2) + np.var(pred["snr_mean_db"])))
        c_mod = float(p.max())
        c_snr = float(snr_confidence(sigma, self.cfg["alpha_s"]))
        confidence = c_mod * c_snr
        order = np.argsort(-p)[:3]
        modulation = MODULATIONS[order[0]]
        anomaly_prob = float(pred["anomaly_probability"].mean())
        fault = "none"
        if anomaly_prob >= self.cfg["binary_anom_threshold"]:
            fault = ANOMALY_TYPES[1 + int(pred["type_probabilities"].mean(0).argmax())]
        decision = decide(modulation=modulation, snr_db=mu, confidence=confidence,
                          tau=self.cfg["tau_star"], anomaly_type=fault, checks=checks)
        iq = x.transpose(1, 0, 2).reshape(2, -1)
        view = iq[:, :2048]
        power = fft_power(x).mean(axis=0)
        return dict(**decision, modulation=decision["effective_modulation"], model_modulation=modulation,
                    top3_predictions=[dict(modulation=MODULATIONS[i], probability=float(p[i])) for i in order],
                    snr_db=mu, snr_std_db=sigma, quality=QUALITY_NAMES[quality_from_snr(mu)],
                    anomaly_prob=anomaly_prob, model_anomaly_type=fault, confidence=confidence,
                    confidence_breakdown=dict(c_mod=c_mod, c_snr=c_snr), signal_checks=checks,
                    num_windows=w, discarded_samples=tail, mc_passes=mc_passes,
                    cfo_compensated=bool(extra_cfo or self.model.cfo_compensate),
                    calibration_matches=bool(self.calibration_path and not extra_cfo and w == 1
                                             and mc_passes == self.cfg["passes"]),
                    waveform=dict(i=view[0].tolist(), q=view[1].tolist()),
                    spectrum=dict(frequency=np.fft.fftshift(np.fft.fftfreq(128)).tolist(),
                                  power_db=(10*np.log10(np.maximum(power, 1e-12))).tolist()),
                    constellation=dict(i=view[0].tolist(), q=view[1].tolist()),
                    inference_ms=round((perf_counter()-started)*1000, 3))
