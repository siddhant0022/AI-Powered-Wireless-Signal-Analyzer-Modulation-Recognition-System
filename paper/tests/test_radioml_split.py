from pathlib import Path

import numpy as np
import pytest

from dataset_loader import load_dataset
from train import load_test_split, load_training_splits


ROOT = Path(__file__).resolve().parents[2]
RADIOML_PATH = ROOT / "data" / "radioml_2016a.npz"


@pytest.mark.skipif(not RADIOML_PATH.is_file(), reason="RadioML archive unavailable")
def test_radioml_split_sizes_and_loader_membership_match_stored_ids():
    with np.load(RADIOML_PATH) as archive:
        X = archive["X"]
        mod = archive["mod"]
        snr = archive["snr"]
        split = archive["split"]

    assert [int(np.count_nonzero(split == value)) for value in (0, 1, 2)] == [
        154_000, 33_000, 33_000,
    ]

    training = load_training_splits(RADIOML_PATH)
    test = load_test_split(RADIOML_PATH)
    for name, split_id in (("train", 0), ("val", 1)):
        expected_indices = np.flatnonzero(split == split_id)
        evaluation = load_dataset(
            name, dataset="radioml", path=RADIOML_PATH
        )
        assert np.array_equal(training[name][0], X[expected_indices])
        assert np.array_equal(training[name][1], mod[expected_indices])
        assert np.array_equal(training[name][2], snr[expected_indices])
        assert np.array_equal(evaluation["X"], X[expected_indices])
        assert np.array_equal(evaluation["mod"], mod[expected_indices])
        assert np.array_equal(evaluation["snr"], snr[expected_indices])

    expected_test_indices = np.flatnonzero(split == 2)
    evaluation_test = load_dataset(
        "test", dataset="radioml", path=RADIOML_PATH
    )
    assert np.array_equal(test[0], X[expected_test_indices])
    assert np.array_equal(test[1], mod[expected_test_indices])
    assert np.array_equal(test[2], snr[expected_test_indices])
    assert np.array_equal(evaluation_test["X"], X[expected_test_indices])
