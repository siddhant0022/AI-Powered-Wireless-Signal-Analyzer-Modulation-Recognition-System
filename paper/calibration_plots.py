"""Render saved calibration records without loading models or data."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(folder, cfg, val, test):
    colors = ["#086F76", "#C44D24", "#534C98"]
    label = "Smoke run" if cfg["smoke"] else "Simulated signals"

    def finish(fig, name, title):
        fig.suptitle(f"{title}  ·  {label}  ·  seed {cfg['seed']}", fontsize=12)
        fig.savefig(folder / f"{name}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.9), layout="constrained")
    for ax, split, values in zip(axes, ["Validation", "Test"], [val, test]):
        occupied = [b for key in ("before", "after") for b in values[key]["bins"] if b["n"]]
        top = min(1., max(.15, max(max(b["confidence"], b["accuracy"]) for b in occupied)*1.2))
        ax.plot([0, top], [0, top], ls="--", color="0.6", lw=1)
        for i, (key, name) in enumerate([("before", "Raw"), ("after", "Scaled")]):
            record = values[key]
            bins = [b for b in record["bins"] if b["n"]]
            ax.plot([b["confidence"] for b in bins], [b["accuracy"] for b in bins],
                    marker=["o", "X"][i], markersize=[9, 6][i], color=colors[i],
                    label=f"{name}   ECE {record['ece']:.4f}")
        ax.set(title=split, xlabel="Mean confidence", ylabel="Empirical accuracy",
               xlim=(0, top), ylim=(0, top), aspect="equal")
        ax.legend(frameon=False, loc="upper left")
        ax.grid(alpha=.15)
    finish(fig, "reliability", "Modulation reliability (15 bins)")

    fig, ax = plt.subplots(figsize=(7.6, 4.6), layout="constrained")
    for i, (name, values) in enumerate([("Validation", val), ("Test", test)]):
        ranked = values["rank_curve"]
        ax.plot(ranked["coverage"], ranked["accuracy"], color=colors[i], label=name)
        point = values["operating_point"]
        if point["n"]:
            ax.scatter(point["coverage"], point["accuracy"], s=55, color=colors[i], zorder=5)
    ax.axhline(cfg["target_accuracy"], ls="--", color="0.45", label="Accuracy target")
    point = test["operating_point"]
    note = f"Frozen threshold {cfg['tau_star']:.2f}  ·  test coverage {point['coverage']:.2%}"
    if not cfg["validation_target_met"]:
        note += "  ·  validation target unmet"
    ax.set(title=note, xlabel="Coverage of normal frames", ylabel="Accepted modulation accuracy",
           xlim=(0, 1), ylim=(0, 1.02))
    ax.grid(alpha=.15)
    ax.legend(frameon=False, loc="center right")
    finish(fig, "coverage", "Confidence ranking across the full score range")

    fig, ax = plt.subplots(figsize=(7.6, 4.6), layout="constrained")
    if len({r["accuracy"] for r in test["window_proxy"]}) == 1:
        ax.text(.5, .28, "All three tiers coincide", transform=ax.transAxes, ha="center")
    for i, (tier, name) in enumerate([("low", "< 0 dB"), ("medium", "0–8 dB"), ("high", "≥ 10 dB")]):
        rows = [r for r in test["window_proxy"] if r["tier"] == tier]
        ax.plot([r["windows"] for r in rows], [r["accuracy"] for r in rows],
                marker=["o", "s", "^"][i], markersize=11-3*i, color=colors[i], label=name)
    ax.axhline(1/11, zorder=0, color="0.5", ls="--", label="Chance")
    ax.set(xticks=[1, 4, 8, 16], xlabel="Windows averaged", ylabel="Modulation accuracy",
           title="Independent frames matched by modulation and exact SNR")
    ax.set_ylim(0, min(1.04, max(.15, ax.get_ylim()[1]*1.18)))
    ax.legend(ncol=4, loc="upper center", frameon=False)
    ax.grid(alpha=.15)
    finish(fig, "windows", "Multi-window proxy")
