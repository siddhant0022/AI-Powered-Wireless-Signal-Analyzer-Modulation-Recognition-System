"""Audit a finished E1–E6 directory without opening any test dataset or running inference."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from paper.protocol import SIZES, digest
from paper.report import flatten
from paper.suite import GRID, SIM, RADIO, plan


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    def reject(value):
        raise ValueError(f"Non-finite number {value} in {path}")
    return json.loads(path.read_text(encoding="utf8"), parse_constant=reject)


def verify(out):
    out = Path(out)
    config = read(out / "config.yaml")
    seeds = config["seeds"]
    selected = read(out / "selected.json")
    experiments = set(config["experiments"])
    runs = plan(experiments, config["use_fft"], config["cfo_compensate"])
    if "grad_only" not in config["runs"]:  # Six-arm reports saved before Phase 3
        runs.pop("grad_only", None)
    require(set(runs) == set(selected), "Missing or unexpected experiment")
    chosen = {out / f for folders in selected.values() for f in folders}
    for marker in ("frozen.json", "test_started.json", "test_metrics.json"):
        require({p.parent for p in out.rglob(marker)} == chosen, f"Invalid {marker} set")
    fits = list(out.rglob("val_metrics.json"))
    expected = len(chosen) + ((len(GRID)-1)*len(seeds) if "all" in runs and config["sweep"] else 0)
    require(len(fits) == expected, "Incorrect candidate count")
    for path in fits:
        folder = path.parent
        spec = read(folder / "config.yaml")
        val = read(path)
        require(val["sha256"] == digest(folder / "best_model.pt"), f"Checkpoint changed in {folder}")
        size = sum(SIZES[s][1] for s in (SIM, RADIO)) if spec["dataset"] == "mixed" else SIZES[spec["dataset"]][1]
        require(val["frames"] == size, f"Unexpected validation split in {folder}")
        with (folder / "history.csv").open(newline="") as f:
            history = list(csv.DictReader(f))
        require([int(h["epoch"]) for h in history] == list(range(1, config["epochs"] + 1)),
                f"Missing epoch in {folder}")
        for row in history:
            score = float(row["val_accuracy"]) - .025*float(row["val_mae_db"] or 0) + float(row["val_f1"] or 0)
            require(np.isclose(score, float(row["score"])), f"Bad score in {folder}")
        best = max(history, key=lambda row: float(row["score"]))
        require(val["epoch"] == int(best["epoch"]) and val["score"] == float(best["score"]),
                f"Non-optimal validation epoch in {folder}")
    if "all" in runs:
        selection = read(out / "selection.json")
        grid = selection["grid"]
        expected_grid = list(GRID) if config["sweep"] else [(1., .5)]
        require([tuple(g["weights"]) for g in grid] == expected_grid, "Unexpected weight grid")
        for pair in grid:
            s, a = pair["weights"]
            scores = []
            for seed in seeds:
                folder = out / "all" / f"s{seed}"
                if config["sweep"]:
                    folder = folder / f"snr{s}_anom{a}"
                scores.append(read(folder / "val_metrics.json")["score"])
            require(scores == pair["scores"] and float(np.mean(scores)) == pair["mean"], "Grid score mismatch")
        require(max(grid, key=lambda g: g["mean"])["weights"] == selection["winner"], "Wrong grid winner")
    records = {}
    passes = 0
    for name, folders in selected.items():
        require(len(folders) == len(seeds), f"Missing seeds for {name}")
        for seed, relative in zip(seeds, folders):
            folder = out / relative
            spec = read(folder / "config.yaml")
            require(spec["seed"] == seed, f"Seed mismatch in {folder}")
            if spec["use_anomaly"]:
                require([spec["lambda_snr"], spec["lambda_anom"]] == selection["winner"], "Wrong weights")
            frozen = read(folder / "frozen.json")
            val = read(folder / "val_metrics.json")
            require(frozen == read(folder / "test_started.json") and
                    frozen == dict(targets=runs[name][1], epoch=val["epoch"], sha256=val["sha256"],
                                   threshold=val.get("threshold")), f"Selection mismatch in {folder}")
            tests = read(folder / "test_metrics.json")
            require(list(tests) == frozen["targets"], "Unexpected test targets")
            for target, m in tests.items():
                passes += 1
                n = 6600 if target == SIM else 33000
                matrix = np.array(m["modulation_confusion"])
                require(m["frames"] == SIZES[target][2] and m["normal"] == n and
                        matrix.shape == (11, 11) and matrix.sum() == n and
                        np.isclose(matrix.trace()/n, m["accuracy"]), "Modulation counts disagree")
                require(set(map(int, m["accuracy_by_snr"])) == set(range(-20, 20, 2)), "Missing SNR level")
                if spec["use_snr"]:
                    require(set(m["mae_by_tier"]) == {"poor", "fair", "good"}, "Missing SNR tier")
                if spec["use_anomaly"]:
                    matrix = np.array(m["type_confusion"])
                    require(matrix.shape == (5, 5) and matrix.sum() == 1059 and len(m["detection"]) == 5
                            and m["threshold"] == frozen["threshold"] and m["tp"] + m["fn"] == 1059
                            and m["tn"] + m["fp"] == 6600, "Anomaly counts or threshold disagree")
                if target == SIM and "E6" in experiments:
                    for field in ("channel", "abs_cfo"):
                        require(sum(g["n"] for g in m[field].values()) == n, f"Missing {field} rows")
                records[name, target, seed] = dict(flatten(m))
    rows = read(out / "summary.json")
    with (out / "summary.csv").open(newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    require(len(rows) == len(csv_rows) and {r["experiment"] for r in rows} == experiments,
            "Missing summary rows")
    for r, csv_row in zip(rows, csv_rows):
        values = [records[r["model"], r["target"], seed][r["metric"]] for seed in seeds]
        require(all(csv_row[k] == ("" if v is None else str(v)) for k,v in r.items()), "CSV mismatch")
        require(all(r[f"s{s}"] == v for s, v in zip(seeds, values)) and
                r["mean"] == float(np.mean(values)) and
                r["std"] == (float(np.std(values, ddof=1)) if len(seeds) > 1 else None),
                "Aggregate mismatch")
    with (out / "tables.csv").open(newline="") as stream:
        compact = list(csv.DictReader(stream))
    require(compact and all(row in csv_rows for row in compact), "Compact table mismatch")
    if "E5" in experiments:
        contrasts = read(out / "E5_ablation.json")
        with (out / "E5_ablation.csv").open(newline="") as stream:
            require(len(list(csv.DictReader(stream))) == len(contrasts) == 6 + int("grad_only" in runs), "Incomplete E5 table")
        for row in contrasts:
            if row["compared_with"]:
                delta = [100*(records[row["model"], SIM, seed]["accuracy"] -
                              records[row["compared_with"], SIM, seed]["accuracy"]) for seed in seeds]
                require(row["delta_pp_mean"] == np.mean(delta), "Paired E5 delta mismatch")
    figures = list((out / "figures").glob("*.png"))
    require({p.name[:2] for p in figures} == experiments, "Missing experiment figure")
    for path in figures:
        with Image.open(path) as image:
            require(all(abs(d-300) < .1 for d in image.info["dpi"]), f"Wrong DPI in {path}")
            image.verify()
    return dict(fits=len(fits), frozen=len(chosen), checkpoint_target_pairs=passes,
                summary_rows=len(rows), table_rows=len(compact), figures=len(figures))


if __name__ == "__main__":
    print(json.dumps(verify(sys.argv[1]), indent=2))
