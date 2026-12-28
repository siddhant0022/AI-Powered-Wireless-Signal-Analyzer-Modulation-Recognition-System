"""Rebuild tables and 300 dpi figures using only stored, frozen metrics."""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dataset_loader import MODULATIONS
from paper.protocol import save


def flatten(obj, prefix=""):
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield from flatten(value, f"{prefix}.{key}" if prefix else key)
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            yield from flatten(value, f"{prefix}.{i}")
    else:
        yield prefix, obj


def summarize(values):
    data = np.asarray(values, dtype=float)
    return float(data.mean()), float(data.std(ddof=1)) if len(data) > 1 else None


def report(out):
    out = Path(out)
    config = json.loads((out / "config.yaml").read_text())
    selected = json.loads((out / "selected.json").read_text())
    seeds = config["seeds"]
    results = {}
    for name, folders in selected.items():
        records = [json.loads((out / f / "test_metrics.json").read_text()) for f in folders]
        if len(records) != len(seeds):
            raise ValueError("Incomplete seed group")
        for target in records[0]:
            results[name, target] = [r[target] for r in records]

    sim, radio = "simulated", "radioml"
    joint = ["sim_snr", "radio_snr", "mixed"]
    groups = {
        "E1": [("all", sim)],
        "E2": [("radio_snr", radio)],
        "E3": [("sim_snr", radio), ("radio_snr", sim)],
        "E4": [(name, dst) for dst in (sim, radio) for name in joint],
        "E5": [(name, sim) for name in ("mod_only", "sim_snr", "all", "plain", "grad_only", "fft_toggle", "cfo_toggle")
               if name in selected],
        "E6": [("all", sim), ("cfo_toggle", sim)],
    }
    rows = []
    for experiment in config["experiments"]:
        for name, target in groups[experiment]:
            flat = [dict(flatten(m)) for m in results[name, target]]
            for metric in flat[0]:
                values = [m[metric] for m in flat]
                mean, std = summarize(values)
                rows.append(dict(experiment=experiment, model=name, target=target, metric=metric,
                                 n=len(values), mean=mean, std=std,
                                 **{f"s{s}": v for s, v in zip(seeds, values)}))
    save(out / "summary.json", rows)
    for file, data in [("summary", rows), ("tables", [
        r for r in rows if r["metric"] in ("accuracy", "mae_db", "f1", "roc_auc") or
        r["metric"].startswith(("detection.", "mae_by_tier.")) or
        r["metric"].endswith(".accuracy")])]:
        with (out / f"{file}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(data)
    if "E5" in config["experiments"]:
        ablations(out, results, groups["E5"], config.get("use_fft", False))
    figures(out, config, results, groups)


def ablations(out, results, keys, fft_reference=False):
    """Paired contrasts use seed-level differences, never differences of SDs."""
    reference = {"sim_snr": "mod_only", "all": "mod_only", "plain": "all",
                 "fft_toggle": "all", "cfo_toggle": "all"}
    if ("grad_only", "simulated") in results:
        raw, spectral = ("fft_toggle", "all") if fft_reference else ("all", "fft_toggle")
        reference.update({raw: "mod_only", "grad_only": raw, spectral: "grad_only"})
    rows = []
    for name, target in keys:
        values = results[name, target]
        baseline = reference.get(name)
        row = dict(model=name, compared_with=baseline, seeds=len(values))
        for key in ("accuracy", "mae_db", "roc_auc", "f1"):
            if key in values[0]:
                row[key + "_mean"], row[key + "_std"] = summarize([m[key] for m in values])
            else:
                row[key + "_mean"] = row[key + "_std"] = None
        row["delta_pp_mean"] = row["delta_pp_std"] = None
        if baseline:
            delta = [100*(a["accuracy"] - b["accuracy"])
                     for a,b in zip(values, results[baseline, target])]
            row["delta_pp_mean"], row["delta_pp_std"] = summarize(delta)
        rows.append(row)
    save(out / "E5_ablation.json", rows)
    with (out / "E5_ablation.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def figures(out, config, results, groups):
    dest = out / "figures"
    dest.mkdir(exist_ok=True)
    colors = ["#006D77", "#C24E29", "#4355A0", "#997023", "#70538F", "#3B677D"]
    labels = {"mod_only": "Mod only", "sim_snr": "Sim + SNR", "radio_snr": "RadioML + SNR",
              "mixed": "Mixed", "plain": "Plain CNN", "all": "All heads",
              "grad_only": "I/Q + isolation",
              "fft_toggle": "Without FFT" if config["use_fft"] else "With FFT",
              "cfo_toggle": "Raw" if config["cfo_compensate"] else "CFO corrected"}
    def finish(fig, filename):
        if config["smoke"]:
            fig.suptitle("Smoke run · limited training data", fontsize=10, color="#94532D")
        fig.savefig(dest / f"{filename}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    def curve(ax, x, y, label, color):
        y = np.asarray(y)
        mean = y.mean(axis=0)
        ax.plot(x, mean, color=color, label=label, lw=2)
        if len(y) > 1:
            std = y.std(axis=0, ddof=1)
            ax.fill_between(x, mean-std, mean+std, color=color, alpha=.15)
        ax.grid(alpha=.18)

    for exp in config["experiments"]:
        keys = groups[exp]
        if exp in ("E1", "E2", "E3"):
            fig, ax = plt.subplots(figsize=(6.6, 4), layout="constrained")
            for color, (name, target) in zip(colors, keys):
                x = list(range(-20, 20, 2))
                y = [[m["accuracy_by_snr"][str(i)] for i in x] for m in results[name, target]]
                curve(ax, x, y, f"{labels[name]} → {target}", color)
            ax.set(xlabel="SNR (dB)", ylabel="Modulation accuracy", ylim=(0, 1), xticks=x[::2])
            ax.legend(frameon=False)
            finish(fig, exp + "_accuracy")
        if exp == "E1":
            runs = results[keys[0]]
            for field, names in [("modulation_confusion", MODULATIONS),
                                 ("type_confusion", ["Tone", "Clip", "Impulse", "OFDM", "Chirp"])]:
                counts = np.array([m[field] for m in runs], float)
                matrix = (counts / counts.sum(axis=2, keepdims=True).clip(min=1)).mean(0)
                fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
                ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
                for (i, j), val in np.ndenumerate(matrix):
                    ax.text(j, i, f"{100*val:.1f}", ha="center", va="center",
                            fontsize=8, color="white" if val > .55 else "#172D42")
                ax.set_xticks(range(len(names)), names, rotation=50, ha="right")
                ax.set_yticks(range(len(names)), names)
                ax.set(xlabel="Predicted class", ylabel="True class", title="Row percentage · mean across seeds")
                finish(fig, exp + "_" + field)
            fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
            curve(axes[0], np.linspace(0, 1, 201), [m["roc_tpr"] for m in runs], "ROC", colors[0])
            axes[0].plot([0,1], [0,1], "--", color="grey")
            axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="Anomaly detection")
            tiers = ["poor", "fair", "good"]
            errors = np.array([[m["mae_by_tier"][t] for t in tiers] for m in runs])
            axes[1].bar(["< 0", "0–<10", "≥ 10"], errors.mean(0), color=colors[:3],
                        yerr=errors.std(0, ddof=1) if len(runs)>1 else None, capsize=4)
            axes[1].set(xlabel="True SNR (dB)", ylabel="MAE (dB)", title="SNR regression")
            finish(fig, "E1_auxiliary")
        if exp in ("E4", "E5"):
            fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
            names = [labels[n] + (" → " + t if exp == "E4" else "") for n,t in keys]
            values = np.array([[m["accuracy"] for m in results[key]] for key in keys])
            ax.barh(names, values.mean(1), color=colors,
                    xerr=values.std(1, ddof=1) if values.shape[1]>1 else None, capsize=3)
            ax.set(xlabel="Modulation accuracy", xlim=(0, max(.15, 1.2*values.max())))
            ax.invert_yaxis()
            finish(fig, exp + "_comparison")
        if exp == "E6":
            fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True, layout="constrained")
            for ax, field, title in zip(axes, ["channel", "abs_cfo"], ["Channel", "Absolute CFO (% of sample rate)"]):
                for i, key in enumerate(keys):
                    runs = results[key]
                    names = list(runs[0][field])
                    y = np.array([[m[field][k]["accuracy"] for k in names] for m in runs])
                    corrected = config["cfo_compensate"] != (key[0] == "cfo_toggle")
                    ax.bar(np.arange(len(names))+(i-.5)*.36, y.mean(0), .36, color=colors[i],
                           yerr=y.std(0,ddof=1) if len(y)>1 else None, capsize=3,
                           label="CFO corrected" if corrected else "Raw")
                ax.set_xticks(range(len(names)), names, rotation=20)
                ax.set(xlabel=title, ylabel="Modulation accuracy")
            axes[0].legend(loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=2, frameon=False)
            finish(fig, "E6_sensitivity")


if __name__ == "__main__":
    report(sys.argv[1])
