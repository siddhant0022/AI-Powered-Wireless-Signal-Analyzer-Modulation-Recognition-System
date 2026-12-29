"""Validate the publication export and derive the unrounded manuscript data without test inference."""
import csv
from pathlib import Path

import numpy as np
from PIL import Image

from paper.verify import verify, read, require
from paper.protocol import save, digest
from paper.calibrate import table

P2 = Path("results_paper/phase2")
P3 = Path("results_paper/phase3")
SEEDS = [2026, 2027, 2028]


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def verify_calibration(selected, archive):
    expected = {"metrics": [], "routing": [], "windows": []}
    for seed, source in zip(SEEDS, selected["all"], strict=True):
        folder = P3 / f"s{seed}"
        cfg = read(folder / "calibration_config.json")
        ckpt = read(P2 / source / "frozen.json")
        claim = read(folder / "test_started.json")
        dsp = read(folder / "check_thresholds.json")
        require(cfg["seed"] == seed and cfg["source"] == source and not cfg["smoke"]
                and cfg["passes"] == 20 and cfg["archive_sha256"] == archive
                and cfg["checkpoint_sha256"] == ckpt["sha256"] == claim["checkpoint_sha256"]
                and cfg["binary_anom_threshold"] == ckpt["threshold"]
                and claim["config_sha256"] == digest(folder/"calibration_config.json"), "Config mismatch")
        require(dsp["normal_frames"] == 6600 and dsp["split"] == "val" and
                dsp["archive_sha256"] == archive,
                "Invalid diagnostic reference")
        for split, count in (("val", 7741), ("test", 7659)):
            m = read(folder / f"{split}_metrics.json")
            require(m["frames"] == count and m["normal"] == 6600, "Wrong denominator")
            row = dict(seed=seed, split=split, T_star=cfg["T_star"], tau_star=cfg["tau_star"],
                       validation_target_met=cfg["validation_target_met"])
            for tag in ("before","after","mc_before","mc_after"):
                hist = m[tag]["bins"]
                ece = sum(b["n"]*abs(b["confidence"]-b["accuracy"]) for b in hist if b["n"])/6600
                require(len(hist)==15 and sum(b["n"] for b in hist)==6600 and
                        np.isclose(ece,m[tag]["ece"]), "ECE mismatch")
                for key in ("ece","nll","brier"):
                    row[f"{key}_{tag}"] = m[tag][key]
            curve = m["curve"]
            require([r["tau"] for r in curve] == [i/100 for i in range(10,96)], "Threshold grid")
            point = next(r for r in curve if r["tau"] == cfg["tau_star"])
            require(point == m["operating_point"] and np.isclose(point["coverage"],point["n"]/6600),
                    "Operating point mismatch")
            if split == "val":
                feasible = [r for r in curve if r["n"] and r["accuracy"]>=cfg["target_accuracy"]]
                require(point == max(feasible, key=lambda r:r["coverage"]) and
                        cfg["validation_target_met"] and m["after"]["nll"]<=m["before"]["nll"],
                        "Validation selection mismatch")
            else:
                require(csv_rows(folder/"coverage.csv")==[strings(r) for r in curve],"Coverage CSV mismatch")
            expected["metrics"].append(dict(row, **point))
            routing = {r["group"]:r for r in m["routing"]}
            require(routing["anomalous"]["frames"] == count-6600 and
                    routing["normal"]["reviewed"] == 6600-point["n"], "Routing counts")
            for r in m["routing"]:
                require(r["fraction"]==r["reviewed"]/r["frames"], "Routing fraction")
                expected["routing"].append(dict(seed=seed,split=split,**r))
            require(len(m["window_proxy"]) == 12, "Missing window rows")
            for r in m["window_proxy"]:
                require(r["frames"] == r["windows"]*r["groups"], "Window denominator")
                expected["windows"].append(dict(seed=seed,split=split,**r))
        for name in ("coverage","windows","reliability"):
            with Image.open(folder / f"{name}.png") as im:
                require(all(abs(x-300)<.1 for x in im.info["dpi"]), "DPI mismatch")
                im.load()
    for name, rows in expected.items():
        require(csv_rows(P3/f"{name}.csv") == [strings(r) for r in rows], name+" CSV mismatch")
    summary = read(P3/"summary.json")
    require(csv_rows(P3/"summary.csv")==[strings(r) for r in summary], "P3 summary CSV")
    for r in summary:
        which = r["table"]
        fields = {"metrics":["split"],"windows":["split","tier","windows"],"routing":["split","group"]}[which]
        vals = [row[r["metric"]] for row in expected[which]
                if "/".join(str(row[k]) for k in fields)==r["group"]]
        require(len(vals)==r["n"]==3 and np.isclose(r["mean"],np.mean(vals))
                and np.isclose(r["std"],np.std(vals,ddof=1)), "P3 summary mismatch")
    return expected


def strings(row):
    return {k: "" if v is None else str(v) for k,v in row.items()}


def audit():
    config = read(P2/"config.yaml")
    require(config["seeds"]==SEEDS and config["epochs"]==60 and config["device"]=="cuda"
            and not config["smoke"], "Expected full GPU study")
    counts = verify(P2)
    selected = read(P2/"selected.json")
    cal = verify_calibration(selected, config["archives_sha256"]["simulated"])
    trials = {k:[read(P2/f/"test_metrics.json") for f in folders] for k,folders in selected.items()}
    rows = []
    def add(name, values, scale=1):
        a = np.asarray(values,dtype=float)*scale
        require(a.shape==(3,) and np.isfinite(a).all(),name)
        rows.append(dict(metric=name, **{f"s{s}":v for s,v in zip(SEEDS,a)},
                         mean=float(a.mean()), std=float(a.std(ddof=1))))
    def get(model, field, target="simulated"):
        return [m[target][field] for m in trials[model]]
    for name, dst in (("all","simulated"),("radio_snr","radioml")):
        bins = get(name,"accuracy_by_snr",dst)
        for lo,hi in ([(-20,0),(0,10),(10,20)] if name=="all" else [(0,20)]):
            add(f"{name}_{lo}_{hi}", [np.mean([b[str(i)] for i in range(lo,hi,2)]) for b in bins],100)
        for b,acc in zip(bins,get(name,"accuracy",dst)):
            require(np.isclose(np.mean(list(b.values())),acc), "SNR weighting")
    add("type_accuracy",[np.trace(m)/np.sum(m) for m in get("all","type_confusion")],100)
    for arm in csv_rows(P2/"E5_ablation.csv"):
        name = arm["model"]
        for key in ("accuracy","mae_db","roc_auc","f1"):
            if arm[key+"_mean"]:
                a = get(name,key)
                require(np.isclose(np.mean(a),float(arm[key+"_mean"])) and
                        np.isclose(np.std(a,ddof=1),float(arm[key+"_std"])),name)
                add(name+"_"+key,a,100 if key=="accuracy" else 1)
        if arm["compared_with"]:
            delta = 100*np.subtract(get(name,"accuracy"),get(arm["compared_with"],"accuracy"))
            require(np.isclose(np.std(delta,ddof=1),float(arm["delta_pp_std"])), name)
            add(name+"_delta",delta)
    for ref in ("all","mod_only"):
        add("fft_vs_"+ref,np.subtract(get("fft_toggle","accuracy"),get(ref,"accuracy")),100)
    for dst,ref in (("simulated","sim_snr"),("radioml","radio_snr")):
        for name in ("sim_snr","radio_snr","mixed"):
            for key in ("accuracy","mae_db"):
                add(f"{name}_{dst}_{key}",get(name,key,dst),100 if key=="accuracy" else 1)
        add("mixed_delta_"+dst,np.subtract(get("mixed","accuracy",dst),get(ref,"accuracy",dst)),100)
    for arm in ("all","cfo_toggle"):
        for key in ("channel","abs_cfo"):
            bins = get(arm,key)
            for label in bins[0]:
                add(arm+"_"+label,[b[label]["accuracy"] for b in bins],100)
    for k in get("all","detection")[0]:
        add("recall_"+k,[d[k] for d in get("all","detection")],100)
    for field in ("T_star","tau_star","coverage","accuracy","ece_before","ece_after",
                  "nll_before","nll_after","brier_before","brier_after","ece_mc_before","ece_mc_after",
                  "nll_mc_before","nll_mc_after","brier_mc_before","brier_mc_after"):
        add("cal_"+field,[r[field] for r in cal["metrics"] if r["split"]=="test"],
            100 if field in ("coverage","accuracy") else 1)
    for group in ("all","normal","low_snr_normal","low_snr_all","anomalous"):
        add("review_"+group,[r["fraction"] for r in cal["routing"]
                            if r["split"]=="test" and r["group"]==group],100)
    for tier in ("low","medium","high"):
        for w in (1,4,8,16):
            add(f"{tier}_{w}",[r["accuracy"] for r in cal["windows"]
                               if r["split"]=="test" and r["tier"]==tier and r["windows"]==w],100)
    table(P3/"publication_metrics.csv", rows)
    save(P3/"verification.json",dict(phase2=counts,phase3_seeds=SEEDS,phase3_figures=9,
                                    summary_rows=len(rows),rmse_db=None,
                                    reason="No per-frame errors or residual second moment in the export."))
    print(counts, len(rows))


if __name__ == "__main__":
    audit()
