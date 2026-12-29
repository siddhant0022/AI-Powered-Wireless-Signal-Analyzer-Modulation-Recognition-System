import numpy as np
import pytest
from scipy.special import softmax

from research.integrity import fingerprint, screen, split_ids
from research.selective import (choose, evaluate, mixture_temperature,
                                operating, ranking)


def test_split_partition_and_content_identity():
    ids = np.array([0, 1, 2])
    parts = split_ids(ids, (1, 1, 1))
    assert parts["train"]["sha256"] != parts["val"]["sha256"]
    assert fingerprint(ids) != fingerprint(ids[::-1])
    with pytest.raises(ValueError):
        split_ids(np.array([0, 3]), (1, 0, 1))
    with pytest.raises(ValueError):
        split_ids(ids, (2, 1, 0))


def test_duplicates_across_partitions_and_sources():
    seen = {}
    frame = np.ones((2, 128), np.float32)
    assert screen([frame, frame], [0, 2], "x", seen) == {"x/0 -> x/2": 1}
    assert screen([frame], [1], "y", seen) == {"x/0 -> y/1": 1}


def test_cutoff_cannot_split_ties_or_manufacture_feasibility():
    r = ranking([1, 1, 0], [True, False, True])
    assert choose(r, .9) is None
    assert choose(r, .6) == 0
    assert r["aurc"] == pytest.approx(.5*2/3 + 1/9)
    with pytest.raises(ValueError):
        ranking([np.nan], [True])


def test_empty_acceptance_is_different_from_infeasible():
    s = np.array([.1, .2, .3])
    hits = np.array([True, False, True])
    assert operating(s, hits, None)["coverage"] is None
    empty = operating(s, hits, .4)
    assert empty["coverage"] == 0 and empty["accuracy"] is None
    row = operating(s, hits, .2)
    assert row["wrong_accepted"] == row["correct_rejected"] == 1
    assert row["errors_rejected"] == 0 and row["accuracy"] == .5


def test_direct_temperature_optimizes_mean_probabilities():
    draws = np.array([[[8., 0.], [0., 1.]], [[9., 0.], [7., 0.]], [[0., 1.], [0., 2.]]])
    y = np.array([0, 1, 1])
    t = mixture_temperature(draws, y, 2.)
    def loss(temp):
        p = softmax(draws/temp, axis=2).mean(1)
        return -np.log(p[np.arange(len(y)), y]).mean()
    assert t > 0 and loss(t) <= min(loss(1), loss(2))
    with pytest.raises(ValueError):
        mixture_temperature(draws, -y, 2.)


def test_validation_only_subgroups_share_one_cutoff():
    rng = np.random.default_rng(5)
    n = 30
    z = rng.normal(size=(n, 3))
    raw = dict(logits=z, draws=rng.normal(size=(n, 5, 3)), snr_db=rng.normal(size=(n, 5)),
               anomaly=np.zeros(n), type_probs=np.zeros((n, 5)))
    args = raw, z.argmax(1), np.tile([-2, 4, 10], 10), 2026, [.85, .90, .95], 5
    frozen, calibration, decisions, bins, curves = evaluate(*args)
    assert len(curves) == 9 and len(decisions) == 9*4*3
    assert len(calibration) == 5*4 and len(bins) == 15*5*4
    for r in decisions:
        assert r["tau"] == frozen["cutoffs"][r["method"]][r["target"]]
        assert r["n"] == (30 if r["tier"] == "all" else 10)
    assert all(r["coverage"] == 1. for r in decisions if r["method"] == "det")


def test_paired_summary_keeps_infeasibility_and_correct_seed_pairing():
    from research.summary import summarize
    data = [dict(seed=s, method=m, tier="all", coverage=v)
            for s,m,v in [(1,"a",.3), (2,"a",.6), (2,"b",.8), (1,"b",.5)]]
    row = summarize(data, ["coverage"], "a", [1,2])[-1]
    assert row["mean"] == pytest.approx(.2) and row["sd"] == pytest.approx(0)
    data[-1]["coverage"] = ""
    assert summarize(data, ["coverage"], "a", [1,2])[-1]["mean"] is None
    with pytest.raises(ValueError):
        summarize(data[:-1], ["coverage"], "a", [1,2])

def test_rule_replay_precedence_and_counts():
    from research.diagnosis import replay, decisions
    frames = np.zeros((3, 2, 128), np.float32)
    frames[:, 0] = 1
    data = dict(X=frames, mod=np.zeros(3, int))
    raw = dict(draws=np.zeros((3, 2, 2)), snr_db=np.zeros((3, 2)), anomaly=np.array([0., 1., 0.]),
               type_probs=np.tile([0., 0., 0., 1., 0.], (3, 1)))
    cfg = dict(T_star=1., alpha_s=5., binary_anom_threshold=.5, tau_star=.7)
    thresholds = dict(papr_f=50., clipping_ratio=2., kurtosis=4.)
    _, hit, arms, rule = replay(data, raw, cfg, thresholds)
    assert rule.tolist() == [2, 2, 2]
    actual = np.array([0, 4, 1])
    report = decisions(actual, hit, *arms["rules"])
    assert report["accepted_accuracy"] is None
    assert report["healthy_alarms"] == report["wrong_type"] == report["correctly_identified"] == 1
    assert decisions(actual, hit, *arms["gated"])["reviewed"] == 2
    assert decisions(actual, hit, *arms["model"])["fault_accepted"] == 1
