"""Compatibility helpers for paper metrics schemas."""
import json


def load_metrics(path):
    """Load v1 or v2 metrics and normalize them to the v2 field layout."""
    with open(path, encoding="utf-8") as stream:
        metrics = json.load(stream)
    if not isinstance(metrics, dict):
        raise ValueError(f"{path} must contain a JSON object")

    version = metrics.get("schema_version", 1)
    if version not in (1, 2):
        raise ValueError(f"Unsupported metrics schema version: {version}")

    normalized = dict(metrics)
    selection = normalized.get("checkpoint_selection")
    if not isinstance(selection, dict):
        selection = {}
    else:
        selection = dict(selection)
    selection.setdefault(
        "rule", normalized.get("checkpoint_selection_rule")
    )
    selection.setdefault("best_epoch", normalized.get("best_epoch"))
    selection.setdefault("best_score", normalized.get("best_score"))

    peak = normalized.get("validation_modulation_accuracy_peak")
    if peak is None:
        legacy_peak = normalized.get("validation_accuracy_max")
        if legacy_peak is None:
            peak = None
        else:
            peak_epoch = legacy_peak.get("epoch")
            peak = {
                "epoch": peak_epoch,
                "accuracy": legacy_peak.get("accuracy"),
                "is_best_checkpoint": (
                    peak_epoch == selection.get("best_epoch")
                    if selection.get("best_epoch") is not None else None
                ),
                "test_accuracy": normalized.get(
                    "test_accuracy_at_max_val_accuracy_epoch"
                ),
                "note": normalized.get("max_accuracy_checkpoint_note"),
            }

    normalized["schema_version"] = 2
    normalized["checkpoint_selection"] = selection
    normalized["validation_modulation_accuracy_peak"] = peak
    normalized.setdefault("snr_estimation", None)
    normalized.pop("checkpoint_selection_rule", None)
    normalized.pop("validation_accuracy_max", None)
    normalized.pop("test_accuracy_at_max_val_accuracy_epoch", None)
    normalized.pop("max_accuracy_checkpoint_note", None)
    return normalized
