"""Run E1-E6 with one shared, validation-selected grid and frozen test passes."""
import argparse
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from dataset_loader import DATASET_FILES
from paper.protocol import development, digest, evaluate, fit, freeze, read_split, save

SIM, RADIO = "simulated", "radioml"
EXPERIMENTS = ("E1", "E2", "E3", "E4", "E5", "E6")
GRID = tuple(itertools.product((.1, .25, .5, 1.), (.25, .5, 1.)))


def settings(seed, epochs, device, dataset, **options):
    return dict(dict(seed=seed, epochs=epochs, device=device, dataset=dataset,
                     use_snr=True, use_anomaly=False, lambda_snr=1., lambda_anom=.5,
                     lambda_type=1., snr_loss_beta=1., residual=True, use_fft=False,
                     cfo_compensate=False), **options)


def plan(experiments, fft=False, cfo=False):
    # Share a single fitted model and prediction set across all applicable tables.
    runs = {}
    def add(name, source, targets, **options):
        runs[name] = (source, targets, options)

    if experiments.intersection({"E1", "E5", "E6"}):
        add("all", SIM, [SIM], use_anomaly=True, use_fft=fft, cfo_compensate=cfo)
    cross = bool(experiments.intersection({"E3", "E4"}))
    if cross or "E5" in experiments:
        add("sim_snr", SIM, [SIM, RADIO] if cross else [SIM])
    if cross or "E2" in experiments:
        add("radio_snr", RADIO, [RADIO, SIM] if cross else [RADIO])
    if "E4" in experiments:
        add("mixed", "mixed", [SIM, RADIO])
    if "E5" in experiments:
        add("mod_only", SIM, [SIM], use_snr=False)
        add("plain", SIM, [SIM], use_anomaly=True, residual=False, use_fft=fft, cfo_compensate=cfo)
        add("grad_only", SIM, [SIM], use_anomaly=True, isolate_aux=True, cfo_compensate=cfo)
        add("fft_toggle", SIM, [SIM], use_anomaly=True, use_fft=not fft, cfo_compensate=cfo)
    if "E5" in experiments or "E6" in experiments:
        add("cfo_toggle", SIM, [SIM], use_anomaly=True, use_fft=fft, cfo_compensate=not cfo)
    return runs


def true_offsets(path, test):
    """Never feed these labels to the network. Recover missing legacy metadata by replay."""
    with np.load(path) as archive:
        if "cfo" in archive:
            offsets = archive["cfo"][archive["split"] == 2]
        else:
            from build_dataset import generate
            replay, _ = generate(SimpleNamespace(seed=2026, per_cell=100,
                                                anomalies_per_type=1500, cfo_max=.01))
            mask = replay["split"] == 2
            for key in ("mod", "snr", "channel", "anomaly_type", "X"):
                if not np.allclose(test[key], replay[key][mask], atol=1e-5, rtol=1e-5):
                    raise ValueError(f"Standard simulator replay mismatch in {key}, refusing E6")
            offsets = replay["cfo"][mask]
    if not .0099 <= np.max(np.abs(offsets)) <= .01:
        raise ValueError("E6 requires the original ±1% CFO benchmark")
    return offsets


def choose(scores):
    """Paired seeds, one weight pair for the whole experiment, grid order breaks ties."""
    return max(scores, key=lambda pair: np.mean(scores[pair]))


def run(args):
    out = args.out_dir.resolve()
    protected = Path(__file__).resolve().parents[1] / "results"
    if out == protected or protected in out.parents:
        raise ValueError("Protected directory")
    out.mkdir(exist_ok=False, parents=True)
    experiments = set(args.experiments)
    runs = plan(experiments, args.use_fft, args.cfo_compensate)
    sources = sorted({s for _, targets, _ in runs.values() for s in targets})
    paths = {s: args.data_dir / DATASET_FILES[s] for s in sources}
    hashes = {s: digest(path) for s, path in paths.items()}
    save(out / "config.yaml", {**vars(args), "out_dir": str(out), "data_dir": str(args.data_dir),
                               "archives_sha256": hashes, "runs": runs, "torch": str(torch.__version__)})
    parts = {s: development(args.data_dir, s, args.smoke) for s in sources}
    if "mixed" in runs:
        parts["mixed"] = {
            split: {key: np.concatenate([parts[s][split][key] for s in sources])
                    for key in parts[SIM][split]} for split in ("train", "val")
        }
    selected = {}
    weights = (1., .5)
    for name, (source, targets, options) in runs.items():
        candidates = GRID if args.sweep and name == "all" else [weights]
        scores = {}
        folders = {}
        for pair in candidates:
            scores[pair], folders[pair] = [], []
            for seed in args.seeds:
                folder = out / name / f"s{seed}"
                if len(candidates) > 1:
                    folder = folder / f"snr{pair[0]}_anom{pair[1]}"
                config = settings(seed, args.epochs, args.device, source, **options,
                                  lambda_snr=pair[0] if options.get("use_anomaly") else 1.,
                                  lambda_anom=pair[1], smoke=args.smoke)
                best = fit(folder, config, **parts[source])
                print(folder.relative_to(out), "validation", round(best["score"], 5), flush=True)
                folders[pair].append(folder)
                scores[pair].append(best["score"])
        winner = choose(scores)
        if name == "all":
            weights = winner
            save(out / "selection.json", dict(winner=winner, grid=[
                dict(weights=k, scores=v, mean=float(np.mean(v))) for k, v in scores.items()]))
        selected[name] = [str(p.relative_to(out).as_posix()) for p in folders[winner]]
        for folder in folders[winner]:
            freeze(folder, targets)
    del parts
    save(out / "selected.json", selected)
    if args.validation_only:
        return
    if hashes != {s: digest(path) for s, path in paths.items()}:
        raise ValueError("Dataset changed during validation")
    tests = {s: read_split(args.data_dir, s, "test") for s in sources}
    if "E6" in experiments:
        tests[SIM]["cfo"] = true_offsets(paths[SIM], tests[SIM])
    for folders in selected.values():
        for folder in folders:
            print("Frozen evaluation", folder, flush=True)
            evaluate(out / folder, tests, args.device)
    from paper.report import report
    report(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments", nargs="+", choices=EXPERIMENTS, default=list(EXPERIMENTS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028])
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("results_paper/phase2"))
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--sweep", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-fft", action="store_true")
    parser.add_argument("--cfo-compensate", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive epochs and distinct seeds")
    args.device = args.device or ("cpu" if args.smoke or not torch.cuda.is_available() else "cuda")
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    run(args)


if __name__ == "__main__":
    main()
