"""Exploratory single-frame decision replay using cached validation MC outputs."""
import argparse
from pathlib import Path

import numpy as np
from anomaly_metrics import binary_metrics, pr_auc_numpy, roc_auc_numpy
from calibration import summarize_draws
from checks import diagnostics, FEATURES
from dataset_loader import ANOMALY_TYPES
from paper.calibrate import table
from paper.protocol import digest, read_split, save
from paper.verify import read, require
from research.integrity import OUT, P3, begin
from rules import decide


def replay(data, raw, cfg, thresholds):
    pred = summarize_draws(raw, cfg["T_star"], cfg["alpha_s"])
    score = pred["anomaly_probability"]
    gate = score >= cfg["binary_anom_threshold"]
    kind = pred["type_probabilities"].argmax(1) + 1
    model_type = np.where(gate, kind, 0)
    review = pred["confidence"] < cfg["tau_star"]
    values = diagnostics(data["X"])
    called, rule = [], []
    for i, fault in enumerate(model_type):
        checks = {k: v[i] for k, v in values.items()}
        checks["flags"] = {k: checks[k] > thresholds[k] for k in FEATURES}
        row = decide(snr_db=pred["snr_mean_db"][i], confidence=pred["confidence"][i],
                     tau=cfg["tau_star"], anomaly_type=ANOMALY_TYPES[fault], checks=checks)
        called.append(ANOMALY_TYPES.index(row["anomaly_type"]))
        rule.append(row["rule"])
    return score, pred["modulation"] == data["mod"], {
        "model": (model_type, np.zeros_like(gate)),
        "gated": (model_type, review & ~gate),
        "rules": (np.array(called), np.array(rule) == 6)}, np.array(rule)


def decisions(actual, hit, called, review):
    normal, alarm = actual == 0, called != 0
    accept = ~(alarm | review)
    eligible = normal & accept
    require(not (alarm & review).any(), "Inconsistent decisions")
    return dict(n=len(hit), normal=int(normal.sum()), faults=int((~normal).sum()),
                healthy_alarms=int((normal & alarm).sum()), normal_accept=int(eligible.sum()),
                accepted_correct=int(hit[eligible].sum()),
                accepted_accuracy=float(hit[eligible].mean()) if eligible.any() else None,
                normal_coverage=float(eligible.sum()/normal.sum()) if normal.any() else None,
                healthy_fpr=float(alarm[normal].mean()) if normal.any() else None,
                missed=int((~normal & ~alarm).sum()), fault_accepted=int((~normal & accept).sum()),
                wrong_type=int((~normal & alarm & (called != actual)).sum()),
                correctly_identified=int((~normal & (called == actual)).sum()),
                reviewed=int(review.sum()), suppressed=int(alarm.sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    hashes = read(args.run/"complete.json")
    require(digest(args.run/"manifest.json") == hashes["manifest.json"], "Changed manifest")
    manifest = read(args.run/"manifest.json")
    inputs = manifest["inputs"]
    require(manifest["stage"] == "validation" and
            digest(args.data/"signal_dataset.npz") == inputs["sha256"], "Wrong validation source")
    data = read_split(args.data, "simulated", "val")
    db, actual = data["snr"], data["anomaly_type"]
    tiers = dict(all=np.ones(len(db), bool), low=db < 0, medium=(db >= 0) & (db < 10), high=db >= 10)
    refs = {s:read(P3/f"s{s}"/"check_thresholds.json") for s in inputs["models"]}
    folder = begin("diagnosis", args, dict(source=manifest["id"], hashes=hashes, thresholds=refs))
    reports, by_type, binary = [], [], []
    for s, spec in inputs["models"].items():
        path = args.run/f"validation_{s}.npz"
        require(hashes[path.name] == digest(path) and refs[s]["archive_sha256"] == inputs["sha256"],
                "Wrong validation cache or thresholds")
        cfg = spec["calibration"]
        with np.load(path) as raw:
            scores, hits, arms, rule = replay(data, raw, cfg, refs[s]["thresholds"])
        labels = actual > 0
        binary.append(dict(seed=s, roc_auc=roc_auc_numpy(labels,scores), pr_auc=pr_auc_numpy(labels,scores),
                           **binary_metrics(labels, scores, cfg["binary_anom_threshold"])))
        for tier, mask in tiers.items():
            for arm, (kind, review) in arms.items():
                row = decisions(actual[mask], hits[mask], kind[mask], review[mask])
                counts = {f"rule_{i}":int((rule[mask]==i).sum()) if arm=="rules" else None
                          for i in range(1,10)}
                reports.append(dict(seed=s, tier=tier, arm=arm, **row, **counts))
                for i, name in enumerate(ANOMALY_TYPES[1:], 1):
                    idx = mask & (actual == i)
                    if idx.any():
                        by_type.append(dict(seed=s, tier=tier, arm=arm, family=name, n=int(idx.sum()),
                                            detection=float((kind[idx]>0).mean()),
                                            identification=float((kind[idx]==i).mean()),
                                            accepted=int(((kind[idx]==0) & ~review[idx]).sum()),
                                            median_model_score=float(np.median(scores[idx]))))
    table(folder/"decision_counts.csv", reports)
    table(folder/"families.csv", by_type)
    table(folder/"binary.csv", binary)
    save(folder/"complete.json", {p.name:digest(p) for p in folder.iterdir()})


if __name__ == "__main__":
    main()
