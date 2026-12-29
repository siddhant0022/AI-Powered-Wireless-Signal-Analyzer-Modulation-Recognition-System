"""Read-only inventory of the original experiment. No historical test inference."""
import argparse
import hashlib
import platform
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import scipy
import torch

import dataset_loader
import simulator
from model import load_model_checkpoint
from paper.audit import verify_calibration
from paper.protocol import SIZES, digest, predict, read_split, save
from paper.verify import read, require, verify

P2 = Path("results_paper/phase2")
P3 = Path("results_paper/phase3")
OUT = Path("results_publication/v1")


def fingerprint(array):
    a = np.ascontiguousarray(array)
    h = hashlib.sha256(str((a.shape, a.dtype.str)).encode())
    h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def begin(kind, args, inputs):
    root = Path.cwd()
    revision = subprocess.check_output(
        ["git", "-c", f"safe.directory={root.as_posix()}", "rev-parse", "HEAD"], text=True
    ).strip()
    now = datetime.now(timezone.utc)
    name = f"{kind}-{now:%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    folder = args.output / name
    folder.mkdir(parents=True, exist_ok=False)
    sources = sorted(p for base in (root, root/"research", root/"paper", root/"api")
                     for p in base.glob("*.py"))
    save(folder/"manifest.json", dict(
        id=name, utc=now.isoformat(), git=revision, training=False, stage=kind,
        settings={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        source_sha256={p.relative_to(root).as_posix(): digest(p) for p in sources},
        inputs=inputs, platform=platform.platform(), processor=platform.processor(),
        threads=torch.get_num_threads(), python=sys.version, numpy=np.__version__,
        scipy=scipy.__version__, torch=str(torch.__version__), cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None))
    print(folder, flush=True)
    return folder


def split_ids(split, sizes):
    require(split.ndim == 1 and np.isin(split, [0, 1, 2]).all(), "Invalid split IDs")
    parts = [np.flatnonzero(split == i).astype("<i8") for i in range(3)]
    require(tuple(map(len, parts)) == tuple(sizes), "Wrong partition sizes")
    return {key: dict(n=len(ids), sha256=fingerprint(ids))
            for key, ids in zip(("train", "val", "test"), parts)}


def screen(x, split, name, seen):
    """Exact duplicate counts relative to first occurrence, including cross-archive."""
    counts = Counter()
    for frame, part in zip(x, split, strict=True):
        key = hashlib.sha256(np.ascontiguousarray(frame)).digest()
        label = f"{name}/{part}"
        if key in seen:
            counts[seen[key]+" -> "+label] += 1
        else:
            seen[key] = label
    return dict(counts)


def inspect(path, name, expected, seen):
    with np.load(path, allow_pickle=False) as data:
        x, split, mod, snr = (data[k] for k in ("X", "split", "mod", "snr"))
        require(x.shape == (len(split), 2, 128) and mod.shape == snr.shape == split.shape,
                "Frame/label mismatch")
        require(np.isin(snr, simulator.SNR_LIST).all(), "Invalid SNR")
        radio = name == "radioml"
        require(np.isin(mod, range(0 if radio else -1, 11)).all(), "Invalid class")
        if not radio:
            fault = data["anomaly_type"]
            require(np.isin(fault, range(6)).all() and
                    np.array_equal(fault > 0, data["anomaly"]) and
                    np.array_equal(mod == -1, fault >= 4) and
                    np.array_equal(data["quality"], np.digitize(snr, [0, 10])),
                    "Fault or quality label mismatch")
        error = max(float(abs((chunk**2).sum(1).mean(1)-1).max())
                    for chunk in np.array_split(x, 64))
        require(np.isfinite(x).all() and error < 1e-5, "Invalid power")
        sha = digest(path)
        return dict(file=str(path), sha256=sha, expected=expected,
                    matches_study=sha == expected if expected else None,
                    splits=split_ids(split, SIZES["radioml" if radio else "simulated"]),
                    fields={k: fingerprint(x if k == "X" else data[k]) for k in data.files},
                    max_power_error=error, duplicates=screen(x, split, name, seen),
                    recording_ids_available=False)


def replay_radio(root, selected):
    val = read_split(root, "radioml", "val")
    rows = []
    for item in selected["radio_snr"]:
        folder = P2/item
        ref = read(folder/"val_metrics.json")
        model, _ = load_model_checkpoint(folder/"best_model.pt")
        logits, snr, _, _ = predict(model, val["X"], "cpu")
        pred = logits.argmax(1)
        matrix = np.zeros((11, 11), dtype=int)
        np.add.at(matrix, (val["mod"], pred), 1)
        mae = float(np.abs(snr.ravel()*20-val["snr"]).mean())
        rows.append(dict(checkpoint=item, sha256=ref["sha256"],
                         confusion_equal=matrix.tolist() == ref["modulation_confusion"],
                         accuracy=float((pred == val["mod"]).mean()),
                         exported_accuracy=ref["accuracy"], mae=mae, exported_mae=ref["mae_db"]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    cfg = read(P2/"config.yaml")
    selected = read(P2/"selected.json")
    require(dataset_loader.MODULATIONS == simulator.MODULATIONS and
            dataset_loader.ANOMALY_TYPES == simulator.ANOMALY_TYPES, "Mapping drift")
    counts = verify(P2)
    verify_calibration(selected, cfg["archives_sha256"]["simulated"])
    seen, archives = {}, {}
    for name, file in [*dataset_loader.DATASET_FILES.items(), ("narrow", "signal_dataset_cfo0001.npz")]:
        path = args.data/file
        if name == "narrow" and not path.exists():
            continue
        archives[name] = inspect(path, name, cfg["archives_sha256"].get(name), seen)
    folder = begin("integrity", args, dict(archives=archives, study=cfg,
                   checkpoints={k:digest(P2/k/"best_model.pt") for v in selected.values() for k in v}))
    save(folder/"checks.json", dict(verified=counts, radio_validation=replay_radio(args.data, selected),
                                    phase3_seeds=cfg["seeds"]))


if __name__ == "__main__":
    main()
