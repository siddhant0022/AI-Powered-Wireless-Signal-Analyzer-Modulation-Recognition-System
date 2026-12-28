"""Fit per-seed calibration on validation, then score a single frozen MC traversal."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax
import torch

from calibration import (WINDOWS, aggregate_windows, calibration_metrics, fit_temperature,
                         sample_frames, select_threshold, selective_curve, summarize_draws)
from model import load_model_checkpoint
from paper.protocol import digest, read_split, save


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def table(path, rows):
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def normal(data):
    return (data["anomaly"] == 0) & (data["mod"] >= 0)


def window_proxy(data, predictions):
    """Matched disjoint blocks, same examples for every W. No temporal IDs in the archive."""
    rows = []
    db, y = data["snr"], data["mod"]
    for tier, eligible in (("low", db < 0), ("medium", (db >= 0) & (db < 10)), ("high", db >= 10)):
        groups = []
        for label in range(11):
            for level in np.unique(db[eligible]):
                indices = np.flatnonzero(normal(data) & (y == label) & (db == level))
                groups.extend(indices[:len(indices)//max(WINDOWS)*max(WINDOWS)])
        if not groups:
            continue
        for w in WINDOWS:
            probs, mu = aggregate_windows(predictions["probabilities"][groups],
                                          predictions["snr_mean_db"][groups], w)
            starts = groups[::w]
            rows.append(dict(tier=tier, windows=w, groups=len(mu), frames=len(groups),
                             accuracy=float((probs.argmax(1) == y[starts]).mean()),
                             snr_mae_db=float(np.abs(mu - db[starts]).mean())))
    return rows


def fit_config(data, samples, config):
    mask = normal(data)
    labels = data["mod"][mask]
    temperature = fit_temperature(samples["logits"][mask], labels)
    pred = summarize_draws(samples, temperature, config["alpha_s"])
    choice = select_threshold(pred["confidence"][mask], pred["modulation"][mask] == labels,
                              config["target_accuracy"])
    return dict(config, T_star=temperature, tau_star=choice["tau"],
                validation_target_met=choice["target_met"], validation_accepted=choice["n"])


def describe(data, samples, config):
    mask = normal(data)
    labels = data["mod"][mask]
    result = dict(frames=len(mask), normal=int(mask.sum()))
    for tag, temperature in (("before", 1.), ("after", config["T_star"])):
        pred = summarize_draws(samples, temperature, config["alpha_s"])
        deterministic = softmax(samples["logits"][mask].astype(float) / temperature, axis=1)
        result[tag] = calibration_metrics(deterministic, labels)
        result["mc_" + tag] = calibration_metrics(pred["probabilities"][mask], labels)
    c = pred["confidence"]
    correct = pred["modulation"][mask] == labels
    result["curve"] = selective_curve(c[mask], correct)
    result["operating_point"] = selective_curve(c[mask], correct, [config["tau_star"]])[0]
    review = c < config["tau_star"]
    groups = {"all": np.ones(len(mask), bool), "normal": mask,
              "low_snr_all": data["snr"] < 0, "low_snr_normal": mask & (data["snr"] < 0),
              "anomalous": data["anomaly"] == 1}
    result["routing"] = [
        dict(group=name, frames=int(idx.sum()), reviewed=int(review[idx].sum()),
             fraction=float(review[idx].mean()) if idx.any() else None)
        for name, idx in groups.items()]
    result["window_proxy"] = window_proxy(data, pred)
    result["mean_snr_std_db"] = float(pred["snr_std_db"].mean())
    result["confidence_range"] = [float(c.min()), float(c.max())]
    # Descriptive ranking only. The operating point always comes from the validation grid.
    order = np.argsort(-c[mask], kind="stable")
    scores = c[mask][order]
    ends = np.flatnonzero(np.r_[scores[1:] != scores[:-1], True])
    counts = ends + 1
    hits = correct[order].cumsum()[ends]
    idx = np.unique(np.linspace(0, len(ends)-1, min(301, len(ends)), dtype=int))
    result["rank_curve"] = dict(coverage=(counts[idx]/len(labels)).tolist(),
                                accuracy=(hits[idx]/counts[idx]).tolist())
    return result


def sample(model, data, config):
    return sample_frames(model, data["X"], passes=config["passes"], seed=config["seed"],
                         batch_size=config["batch_size"])


def prepare(source, folder, data, device, config):
    path = source / "best_model.pt"
    frozen = read(source / "frozen.json")
    if "simulated" not in frozen["targets"] or digest(path) != frozen["sha256"]:
        raise ValueError("Checkpoint does not match simulated frozen selection")
    model, saved = load_model_checkpoint(path)
    if (saved["threshold"] is None or saved["threshold"] != frozen["threshold"]
            or saved["epoch"] != frozen["epoch"] or model.dropout != .3):
        raise ValueError("Expected the selected all-heads checkpoint and dropout p=0.3")
    model.to(device).eval().requires_grad_(False)
    folder.mkdir()
    samples = sample(model, data, config)
    fitted = fit_config(data, samples, dict(config, checkpoint_sha256=frozen["sha256"],
                        binary_anom_threshold=saved["threshold"], dropout=model.dropout))
    save(folder / "calibration_config.json", fitted)
    save(folder / "val_metrics.json", describe(data, samples, fitted))
    return model, digest(folder / "calibration_config.json")


def score_once(folder, model, expected_hash, test):
    path = folder / "calibration_config.json"
    if digest(path) != expected_hash:
        raise ValueError("Calibration configuration changed after selection")
    config = read(path)
    if (folder / "test_metrics.json").exists():
        raise FileExistsError("Already evaluated")
    with (folder / "test_started.json").open("x") as f:
        json.dump(dict(config_sha256=expected_hash, checkpoint_sha256=config["checkpoint_sha256"]), f)
    result = describe(test, sample(model, test, config), config)
    save(folder / "test_metrics.json", result)


def generate_report(out):
    from paper.calibration_plots import plot
    folders = sorted(out.glob("s[0-9]*"))
    metrics, routing, windows = [], [], []
    for folder in folders:
        cfg = read(folder / "calibration_config.json")
        val, test = [read(folder / f"{name}_metrics.json") for name in ("val", "test")]
        for split, values in (("val", val), ("test", test)):
            row = dict(seed=cfg["seed"], split=split, T_star=cfg["T_star"], tau_star=cfg["tau_star"],
                       validation_target_met=cfg["validation_target_met"])
            for tag in ("before", "after", "mc_before", "mc_after"):
                for metric in ("ece", "nll", "brier"):
                    row[f"{metric}_{tag}"] = values[tag][metric]
            row.update(values["operating_point"])
            metrics.append(row)
            routing.extend(dict(seed=cfg["seed"], split=split, **v) for v in values["routing"])
            windows.extend(dict(seed=cfg["seed"], split=split, **v) for v in values["window_proxy"])
        table(folder / "coverage.csv", test["curve"])
        plot(folder, cfg, val, test)
    summary = []
    for file, rows, fields in (("metrics", metrics, ["split"]), ("routing", routing, ["split", "group"]),
                               ("windows", windows, ["split", "tier", "windows"])):
        table(out / f"{file}.csv", rows)
        groups = sorted(set(tuple(r[k] for k in fields) for r in rows))
        for group in groups:
            selected = [r for r in rows if tuple(r[k] for k in fields) == group]
            for key in rows[0]:
                if key in fields or key in ("seed", "tau"):
                    continue
                values = [r[key] for r in selected if r[key] is not None]
                summary.append(dict(table=file, group="/".join(map(str, group)), metric=key,
                                    n=len(values), mean=float(np.mean(values)) if values else None,
                                    std=float(np.std(values, ddof=1)) if len(values)>1 else None))
    table(out / "summary.csv", summary)
    save(out / "summary.json", summary)


def run(args):
    root, out = args.phase2_dir, args.out_dir
    study = read(root / "config.yaml")
    selected = read(root / "selected.json")["all"]
    sources = dict(zip(study["seeds"], selected, strict=True))
    seeds = args.seeds or list(sources)
    if len(set(seeds)) != len(seeds) or not set(seeds).issubset(sources):
        raise ValueError("Choose distinct seeds from the Phase 2 selection")
    archive = args.data_dir / "signal_dataset.npz"
    fingerprint = study["archives_sha256"]["simulated"]
    if digest(archive) != fingerprint:
        raise ValueError("Expected the same archive as Phase 2")
    out.mkdir(parents=True, exist_ok=False)
    val = read_split(args.data_dir, "simulated", "val")
    prepared = {}
    for seed in seeds:
        folder = out / f"s{seed}"
        cfg = dict(seed=seed, passes=20, batch_size=256, alpha_s=args.alpha_s,
                   target_accuracy=args.target, archive_sha256=fingerprint, smoke=study["smoke"],
                   source=sources[seed], device=args.device, bins=15, temperature_bounds=[.01, 100.],
                   tau_grid=[.1, .95, .01], snr_confidence="1/(1+sigma_db/alpha_s)")
        prepared[folder] = prepare(root / sources[seed], folder, val, args.device, cfg)
        print("Froze calibration", folder, flush=True)
    if digest(archive) != fingerprint:
        raise ValueError("Archive changed during calibration")
    test = read_split(args.data_dir, "simulated", "test")
    for folder, (model, config_hash) in prepared.items():
        score_once(folder, model, config_hash, test)
        print("Scored", folder, flush=True)
    generate_report(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase2-dir", type=Path, default=Path("results_paper/_smoke/phase2"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("results_paper/_smoke/phase3"))
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--alpha-s", type=float, default=5.)
    parser.add_argument("--target", type=float, default=.90)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.report_only:
        generate_report(args.out_dir)
        return
    if args.device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    run(args)


if __name__ == "__main__":
    main()
