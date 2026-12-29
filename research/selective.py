"""Fit exploratory confidence policies on historical validation only."""
import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import entr, log_softmax, logsumexp, softmax

from calibration import calibration_metrics, fit_temperature, sample_frames, summarize_draws
from model import load_model_checkpoint
from paper.calibrate import normal, table
from paper.protocol import digest, read_split, save
from paper.verify import read, require
from research.integrity import OUT, P2, P3, begin, split_ids
from paper.protocol import SIZES


def mixture_temperature(draws, labels, reference):
    """Keep draws fixed. Compare the bounded optimum with both baselines and endpoints."""
    z = np.asarray(draws, dtype=float)
    y = np.asarray(labels)
    if (z.ndim != 3 or not len(z) or z.shape[1] < 2 or not np.isfinite(z).all()
            or y.shape != (len(z),) or y.dtype.kind not in "iu"
            or np.any((y < 0) | (y >= z.shape[2])) or not np.exp(-np.log(100.)) <= reference <= np.exp(np.log(100.))):
        raise ValueError("Invalid mixture inputs")

    def objective(t):
        logp = log_softmax(z / np.exp(t), axis=-1)[np.arange(len(y)), :, y]
        return float(np.log(z.shape[1]) - logsumexp(logp, axis=1).mean())

    limit = np.log(100.)
    opt = minimize_scalar(objective, method="bounded", bounds=(-limit, limit))
    if not opt.success:
        raise RuntimeError(opt.message)
    best = min([0., np.log(reference), opt.x, -limit, limit], key=objective)
    return float(np.exp(best))


def ranking(score, hit):
    """Right endpoint risk integral. No threshold can split a tie."""
    score, hit = np.asarray(score, float), np.asarray(hit, bool)
    if score.ndim != 1 or not score.size or not np.isfinite(score).all() or hit.shape != score.shape:
        raise ValueError("Invalid ranking")
    order = np.argsort(-score, kind="stable")
    scores = score[order]
    last = np.flatnonzero(np.r_[scores[1:] != scores[:-1], True])
    n = last + 1
    risk = np.cumsum(~hit[order])[last] / n
    coverage = n / len(score)
    return dict(tau=scores[last], risk=risk, coverage=coverage,
                aurc=float(np.diff(coverage, prepend=0.) @ risk))


def choose(curve, target):
    if not 0 < target <= 1:
        raise ValueError("Invalid target")
    valid = np.flatnonzero(1-curve["risk"] >= target)
    return float(curve["tau"][valid[-1]]) if len(valid) else None


def operating(score, hit, tau):
    n = len(hit)
    if tau is None:
        return dict(n=n, accepted=None, coverage=None, accuracy=None, rejection=None,
                    risk=None, wrong_accepted=None, errors_rejected=None, correct_rejected=None,
                    total_errors=int((~hit).sum()))
    take = score >= tau
    a = int(take.sum())
    wrong = int((take & ~hit).sum())
    return dict(n=n, accepted=a, coverage=a/n, accuracy=(a-wrong)/a if a else None,
                rejection=(n-a)/n, risk=wrong/a if a else None, wrong_accepted=wrong,
                errors_rejected=int((~take & ~hit).sum()), correct_rejected=int((~take & hit).sum()),
                total_errors=int((~hit).sum()))


def distributions(samples, t_det, t_mix, alpha):
    z = samples["logits"].astype(float)
    p = {"det":softmax(z, axis=1), "det_T":softmax(z/t_det, axis=1)}
    scores = {}
    for name, t in (("mc", 1.), ("mc_det_T", t_det), ("mc_mix_T", t_mix)):
        pred = summarize_draws(samples, t, alpha)
        p[name] = pred["probabilities"]
        if name != "mc":
            scores["joint_"+name] = (name, pred["confidence"])
    for name, prob in p.items():
        scores[name] = (name, prob.max(1))
    scores["negative_entropy"] = ("mc", -entr(p["mc"]).sum(1))
    scores["negative_energy"] = ("det", logsumexp(z, axis=1))
    return p, scores


def evaluate(samples, y, db, seed, targets, alpha):
    td = fit_temperature(samples["logits"], y)
    tm = mixture_temperature(samples["draws"], y, td)
    prob, scores = distributions(samples, td, tm, alpha)
    groups = dict(all=np.ones(len(y), bool), low=db < 0, medium=(db >= 0) & (db < 10), high=db >= 10)
    metrics, policies, bins, curves = [], [], [], {}
    for tier, mask in groups.items():
        if not mask.any():
            continue
        for name, p in prob.items():
            data = calibration_metrics(p[mask], y[mask])
            info = dict(seed=seed, tier=tier, method=name)
            bins.extend(dict(**info, **b) for b in data.pop("bins"))
            metrics.append(dict(**info, **data))
    frozen = dict(seed=seed, deterministic_T=td, mixture_T=tm, alpha_s=alpha, cutoffs={})
    for method, (name, score) in scores.items():
        hit = prob[name].argmax(1) == y
        curve = ranking(score, hit)
        curves[method] = curve
        thresholds = {str(t):choose(curve, t) for t in targets}
        frozen["cutoffs"][method] = thresholds
        for tier, mask in groups.items():
            if not mask.any():
                continue
            aurc = ranking(score[mask], hit[mask])["aurc"]
            for target, tau in thresholds.items():
                policies.append(dict(seed=seed, method=method, tier=tier, target=target,
                                     feasible=tau is not None, tau=tau, aurc=aurc,
                                     **operating(score[mask], hit[mask], tau)))
    return frozen, metrics, policies, bins, curves


def plot(folder, curves, bins, seed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), layout="constrained")
    for index, (name, curve) in enumerate(curves.items()):
        axes[0].step(curve["coverage"], curve["risk"], where="pre", label=name,
                     linestyle=["-", "--", ":", "-."][index % 4])
    axes[0].set(xlabel="Normal coverage", ylabel="Selective risk")
    axes[1].plot([0, 1], [0, 1], color=".5", linestyle=":")
    for idx, name in enumerate(dict.fromkeys(b["method"] for b in bins)):
        group = [b for b in bins if b["tier"] == "all" and b["method"] == name]
        occupied = [b for b in group if b["n"]]
        axes[1].plot([b["confidence"] for b in occupied], [b["accuracy"] for b in occupied],
                     marker="os^Dx"[idx], label=name, markersize=4)
        axes[2].stairs([b["n"] for b in group], np.linspace(0, 1, len(group)+1),
                       label=name, linestyle=["-", "--", ":", "-.", "-"][idx])
    axes[1].set(xlabel="Mean confidence", ylabel="Empirical accuracy")
    axes[2].set(xlabel="Top probability", ylabel="Normal frames")
    for axis in axes:
        axis.legend(fontsize=7)
        axis.grid(alpha=.2)
    fig.suptitle(f"Historical validation only | seed {seed}")
    for ext in ("png", "pdf"):
        fig.savefig(folder/f"validation_{seed}.{ext}", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    parser.add_argument("--targets", nargs="+", type=float, default=[.85, .90, .95])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    source = args.data/"signal_dataset.npz"
    sha = digest(source)
    cfg = read(P2/"config.yaml")
    selected = dict(zip(cfg["seeds"], read(P2/"selected.json")["all"], strict=True))
    require(sha == cfg["archives_sha256"]["simulated"], "Simulated archive mismatch")
    require(len(set(args.seeds)) == len(args.seeds) and set(args.seeds) <= set(selected), "Invalid seeds")
    require(len(set(args.targets)) == len(args.targets) and all(0 < t <= 1 for t in args.targets),
            "Invalid targets")
    with np.load(source) as data:
        ids = split_ids(data["split"], SIZES["simulated"])["val"]
    inputs = {}
    for seed in args.seeds:
        ref = read(P3/f"s{seed}"/"calibration_config.json")
        folder = P2/selected[seed]
        require(ref["archive_sha256"] == sha and ref["seed"] == seed and not ref["smoke"]
                and ref["source"] == selected[seed] and ref["checkpoint_sha256"] ==
                digest(folder/"best_model.pt") == read(folder/"frozen.json")["sha256"], "Bad source")
        inputs[seed] = dict(calibration=ref, training=read(folder/"config.yaml"))
    out = begin("validation", args, dict(dataset=str(source), sha256=sha, val=ids, models=inputs))
    val = read_split(args.data, "simulated", "val")
    mask = normal(val)
    require(mask.sum() == 6600, "Expected 6600 eligible validation frames")
    metrics, policies, bins, frozen = [], [], [], []
    for seed in args.seeds:
        ref = inputs[seed]["calibration"]
        model, _ = load_model_checkpoint(P2/ref["source"]/"best_model.pt")
        raw = sample_frames(model.to(args.device), val["X"], seed=seed, passes=ref["passes"],
                            batch_size=ref["batch_size"])
        np.savez_compressed(out/f"validation_{seed}.npz", **raw)
        item, ms, ps, bs, curves = evaluate({k:v[mask] for k,v in raw.items()}, val["mod"][mask],
                                           val["snr"][mask], seed, args.targets, ref["alpha_s"])
        frozen.append(item)
        metrics.extend(ms)
        policies.extend(ps)
        bins.extend(bs)
        plot(out, curves, bs, seed)
        print(seed, item["deterministic_T"], item["mixture_T"], flush=True)
    table(out/"calibration.csv", metrics)
    table(out/"policies.csv", policies)
    table(out/"bins.csv", bins)
    save(out/"validation_fit.json", frozen)
    save(out/"complete.json", {p.name:digest(p) for p in out.iterdir() if p.is_file()})


if __name__ == "__main__":
    main()
