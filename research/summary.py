"""Paired descriptive summaries of a completed validation run. No fitting or test data."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from paper.calibrate import table
from paper.protocol import digest, save
from paper.verify import read, require
from research.integrity import OUT, begin


def summarize(rows, fields, reference, seeds):
    groups = defaultdict(dict)
    for row in rows:
        key = (row["tier"], row.get("target", ""), row["method"])
        seed = int(row["seed"])
        require(seed not in groups[key], "Duplicate row")
        groups[key][seed] = row
    results = []
    for (tier, target, name), by_seed in groups.items():
        baseline = groups[tier, target, reference]
        require(set(by_seed) == set(baseline) == set(seeds), "Unpaired seeds")
        for field in fields:
            values = [float(by_seed[s][field]) if by_seed[s][field] != "" else None for s in seeds]
            diffs = [v-float(baseline[s][field]) if v is not None and baseline[s][field] != ""
                     else None for v, s in zip(values, seeds)]
            for contrast, data in [("absolute", values), ("minus_"+reference, diffs)]:
                complete = None not in data
                results.append(dict(tier=tier, target=target, method=name, metric=field,
                                    contrast=contrast, **{f"s{s}":v for s,v in zip(seeds,data)},
                                    mean=float(np.mean(data)) if complete else None,
                                    sd=float(np.std(data, ddof=1)) if complete and len(data)>1 else None))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    stamp = read(args.run/"complete.json")
    for name in ("manifest.json", "calibration.csv", "policies.csv"):
        require(digest(args.run/name) == stamp[name], "Input changed")
    source = read(args.run/"manifest.json")
    require(source["stage"] == "validation", "Wrong input stage")
    seeds = source["settings"]["seeds"]
    out = begin("summary", args, dict(source=source["id"], files=stamp))
    for name, fields, baseline in [
            ("policies", ["coverage", "accuracy", "aurc", "risk", "rejection"], "joint_mc_det_T"),
            ("calibration", ["ece", "nll", "brier"], "mc_det_T")]:
        with (args.run/f"{name}.csv").open(encoding="utf8", newline="") as f:
            rows = summarize(csv.DictReader(f), fields, baseline, seeds)
        table(out/f"{name}.csv", rows)
        for r in rows:
            if r["tier"] == "all" and r["contrast"] == "absolute" and r["target"] in ("0.9", ""):
                if r["metric"] in ("coverage", "aurc", "nll", "ece", "brier"):
                    print(r["method"], r["metric"], r["mean"], r["sd"])
    save(out/"complete.json", {p.name:digest(p) for p in out.iterdir()})


if __name__ == "__main__":
    main()
