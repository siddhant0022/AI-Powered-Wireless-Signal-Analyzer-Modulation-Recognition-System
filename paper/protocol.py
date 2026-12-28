"""Validation-only fitting and one irreversible evaluation per selected checkpoint."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from anomaly_metrics import binary_metrics, roc_auc_numpy, roc_curve_numpy
from dataset_loader import ANOMALY_TYPES, DATASET_FILES, load_dataset
from model import MultiTaskCNN, checkpoint_payload, load_model_checkpoint, unpack_model_output
from train import (_make_loader, _make_anomaly_loader, _run_epoch,
                   _run_anomaly_epoch, set_seed)

BATCH = 256
SIZES = {"simulated": (36100, 7741, 7659), "radioml": (154000, 33000, 33000)}


def save(path, obj):
    # JSON is also valid YAML 1.2. Reject non-finite numbers in either format.
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def subset(data, index):
    return {k: v[index] for k, v in data.items()}


def read_split(root, source, split):
    data = load_dataset(split, dataset=source, path=Path(root) / DATASET_FILES[source])
    expected = SIZES[source][("train", "val", "test").index(split)]
    if len(data["X"]) != expected:
        raise ValueError(f"Expected {expected} {source} {split} frames")
    return data


def development(root, source, smoke):
    parts = {}
    for split in ("train", "val"):
        data = read_split(root, source, split)
        if smoke and split == "train":
            data = subset(data, np.random.default_rng(2026).choice(len(data["X"]), 512, replace=False))
        parts[split] = data
    return parts


@torch.inference_mode()
def predict(model, x, device):
    model.eval()
    batches = []
    for start in range(0, len(x), BATCH):
        frames = torch.as_tensor(x[start:start+BATCH], device=device, dtype=torch.float32)
        outputs = unpack_model_output(model(frames))
        batches.append([t.cpu().numpy() if t is not None else None for t in outputs])
    return [np.concatenate(col) if col[0] is not None else None for col in zip(*batches)]


def confusion(labels, preds, n):
    matrix = np.zeros((n, n), dtype=int)
    np.add.at(matrix, (labels, preds), 1)
    return matrix.tolist()


def metrics(data, outputs, *, validation=False, threshold=None):
    logits, snr, binary, types = outputs
    normal = (data["anomaly"] == 0) & (data["mod"] >= 0)
    pred = logits.argmax(1)
    correct = pred == data["mod"]
    db = data["snr"]
    result = dict(frames=len(pred), normal=int(normal.sum()),
                  accuracy=float(correct[normal].mean()),
                  modulation_confusion=confusion(data["mod"][normal], pred[normal], 11))
    result["accuracy_by_snr"] = {
        str(i): float(correct[normal & (db == i)].mean()) for i in np.unique(db[normal])
    }
    if snr is not None:
        error = np.abs(snr.ravel() * 20 - db)
        result["mae_db"] = float(error[normal].mean())
        result["mae_by_tier"] = {
            name: float(error[normal & mask].mean())
            for name, mask in (("poor", db < 0), ("fair", (db >= 0) & (db < 10)),
                               ("good", db >= 10)) if (normal & mask).any()
        }
    if binary is not None:
        labels = data["anomaly"]
        scores = torch.sigmoid(torch.from_numpy(binary)).numpy().ravel().astype(float)
        fpr, tpr, cutoffs = roc_curve_numpy(labels, scores)
        if validation:
            # Descending unique thresholds, highest threshold wins exact F1 ties.
            tp = np.rint(tpr * labels.sum())
            fp = np.rint(fpr * (len(labels) - labels.sum()))
            threshold = float(cutoffs[np.argmax(2 * tp / (labels.sum() + tp + fp))])
        if threshold is None:
            raise ValueError("Frozen validation threshold required")
        result.update(binary_metrics(labels, scores, threshold))
        result["roc_auc"] = roc_auc_numpy(labels, scores)
        result["roc_tpr"] = np.interp(np.linspace(0, 1, 201), fpr, tpr).tolist()
        faults = data["anomaly_type"]
        mask = faults > 0
        result["type_confusion"] = confusion(faults[mask]-1, types[mask].argmax(1), 5)
        result["detection"] = {
            name: float((scores[faults == i] >= threshold).mean())
            for i, name in enumerate(ANOMALY_TYPES[1:], 1) if (faults == i).any()
        }
    if "cfo" in data:
        mag = np.abs(data["cfo"])
        bins = np.digitize(mag, [.002, .004, .006, .008])
        for group, ids, names in [
            ("channel", data["channel"], ["AWGN", "Rayleigh"]),
            ("abs_cfo", bins, ["0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0"]),
        ]:
            result[group] = {}
            for i, name in enumerate(names):
                selected = normal & (ids == i)
                if selected.any():
                    result[group][name] = dict(n=int(selected.sum()),
                                               accuracy=float(correct[selected].mean()))
    return result


def fit(folder, config, train, val):
    """No test data or dataset path is accepted here."""
    folder.mkdir(parents=True, exist_ok=False)
    seed, device = config["seed"], config["device"]
    set_seed(seed)
    anomaly = config["use_anomaly"]
    snr = config["use_snr"]
    if not anomaly:
        train = subset(train, (train["anomaly"] == 0) & (train["mod"] >= 0))
    model = MultiTaskCNN(use_snr=snr, use_anomaly=anomaly, use_anomaly_type=anomaly,
                         isolate_aux=config.get("isolate_aux"),
                         use_fft=config["use_fft"], residual=config["residual"],
                         cfo_compensate=config["cfo_compensate"],
                         snr_loss_beta=config["snr_loss_beta"]).to(device)
    config = dict(config, model=model.get_config(), batch_size=BATCH, optimizer="Adam",
                  lr=.001, weight_decay=.0001, train_frames=len(train["X"]),
                  selection="accuracy - 0.025 * mae_db + f1 (absent terms zero)")
    save(folder / "config.yaml", config)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    fields = [train[k] for k in ("X", "mod", "snr")]
    if anomaly:
        labels = train["anomaly"]
        loader = _make_anomaly_loader(fields + [labels, train["anomaly_type"]], BATCH, True, device)
        pos_weight = torch.tensor(float((labels == 0).sum() / labels.sum()), device=device)
    else:
        loader = _make_loader(fields, BATCH, True, device, snr)
    kwargs = dict(optimizer=optimizer, lambda_snr=config["lambda_snr"],
                  snr_loss_beta=config["snr_loss_beta"])
    best = None
    with (folder / "history.csv").open("w", newline="") as log:
        writer = csv.writer(log)
        writer.writerow(["epoch", "train_loss", "val_accuracy", "val_mae_db", "val_f1", "threshold", "score"])
        for epoch in range(1, config["epochs"] + 1):
            if anomaly:
                loss = _run_anomaly_epoch(model, loader, device, pos_weight,
                                          lambda_anom=config["lambda_anom"], **kwargs)["total_loss"]
            else:
                loss = _run_epoch(model, loader, torch.nn.CrossEntropyLoss(), device,
                                  use_snr=snr, **kwargs)[0]
            m = metrics(val, predict(model, val["X"], device), validation=True)
            score = m["accuracy"] - .025 * m.get("mae_db", 0) + m.get("f1", 0)
            if not np.isfinite([loss, score]).all():
                raise ValueError("Nonfinite training or validation result")
            writer.writerow([epoch, loss, m["accuracy"], m.get("mae_db"), m.get("f1"),
                             m.get("threshold"), score])
            log.flush()
            if best is None or score > best["score"]:
                best = dict(m, score=score, epoch=epoch)
                torch.save(checkpoint_payload(model, epoch=epoch, threshold=m.get("threshold")),
                           folder / "best_model.pt")
    best["sha256"] = digest(folder / "best_model.pt")
    save(folder / "val_metrics.json", best)
    return best


def freeze(folder, targets):
    if not targets or len(targets) != len(set(targets)):
        raise ValueError("Declare each test target exactly once")
    val = json.loads((folder / "val_metrics.json").read_text())
    record = dict(targets=targets, sha256=val["sha256"], epoch=val["epoch"],
                  threshold=val.get("threshold"))
    with (folder / "frozen.json").open("x") as stream:
        json.dump(record, stream)


def evaluate(folder, tests, device):
    """Each frozen model sees every row of each declared target exactly once."""
    frozen = json.loads((folder / "frozen.json").read_text())
    targets = frozen["targets"]
    if not targets or len(set(targets)) != len(targets) or not set(targets).issubset(tests):
        raise ValueError("Invalid test targets")
    path = folder / "best_model.pt"
    if digest(path) != frozen["sha256"]:
        raise ValueError("Frozen weights changed")
    model, saved = load_model_checkpoint(path)
    if saved["epoch"] != frozen["epoch"] or saved["threshold"] != frozen["threshold"]:
        raise ValueError("Frozen selection changed")
    if (folder / "test_metrics.json").exists():
        raise FileExistsError("Test metrics already exist")
    model.to(device).requires_grad_(False)
    # Exclusive claim before the first forward, including on interrupted evaluations.
    with (folder / "test_started.json").open("x") as stream:
        json.dump(frozen, stream)
    results = {}
    for source in targets:
        data = tests[source]
        outputs = predict(model, data["X"], device)
        results[source] = metrics(data, outputs, threshold=frozen["threshold"])
    save(folder / "test_metrics.json", results)
    return results
