"""S19's router sweep (eval/router.py), on made-up per-case arrays."""

import math

import numpy as np
import pytest

from eval import router


def arrays(tp, bugs, fp=None, control=None):
    n = len(tp)
    return {
        "tp": np.array(tp, dtype=float),
        "bugs": np.array(bugs, dtype=float),
        "fp": np.array(fp or [0] * n, dtype=float),
        "comments": np.ones(n),
        "control": np.array(control or [False] * n),
        "error": np.zeros(n),
        "not_reviewed": np.zeros(n),
    }


def test_escalates_the_least_confident_share():
    conf = np.array([0.9, -1.0, 0.5, -2.0])
    assert router.escalated(conf, 0.5).tolist() == [False, True, False, True]
    assert not router.escalated(conf, 0.0).any() and router.escalated(conf, 1.0).all()


def test_routed_takes_the_frontier_case_where_escalated():
    local, frontier = arrays([0, 1], [1, 1]), arrays([1, 0], [1, 1])
    [mixed] = router.routed([local], [frontier], np.array([True, False]))
    assert mixed["tp"].tolist() == [1, 1]


def test_auroc_ranks_successes_above_failures():
    fail = np.array([0, 0, 1, 1])
    assert router.auroc(np.array([0.9, 0.8, 0.1, 0.2]), fail) == 1.0
    assert router.auroc(np.array([0.1, 0.2, 0.9, 0.8]), fail) == 0.0
    assert router.auroc(np.ones(4), fail) == 0.5
    assert math.isnan(router.auroc(np.ones(2), np.zeros(2)))


def test_failed_counts_misses_and_false_alarms_in_most_runs():
    a = arrays([1, 0, 0], [1, 1, 0], fp=[0, 0, 1], control=[False, False, True])
    b = arrays([1, 1, 0], [1, 1, 0], fp=[0, 0, 1], control=[False, False, True])
    assert router.failed([a, a, b]).tolist() == [0, 1, 1]


def test_threshold_escalates_the_same_share():
    conf = np.array([-0.1, -0.5, -0.3, -0.9])
    t = router.threshold_at(conf, 0.5)
    assert ((conf < t).mean(), t) == (0.5, pytest.approx(-0.4))
    assert router.threshold_at(conf, 0.0) == -math.inf
    assert router.threshold_at(conf, 1.0) == math.inf


def test_agreement_is_the_share_of_matching_run_pairs():
    a = {"x": frozenset({("sql_injection", 3)}), "y": frozenset()}
    b = {"x": frozenset({("sql_injection", 3)}), "y": frozenset({("null_check", 1)})}
    assert router.agreement([a, a, b], ["x", "y"]).tolist() == [1.0, pytest.approx(1 / 3)]
    assert np.isnan(router.agreement([a], ["x"])).all()


def test_held_out_classifier_learns_a_clear_feature():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(200, 2))
    fail = (x[:, 0] > 0).astype(float)
    success = router.held_out(x, fail)
    assert router.auroc(success, fail) > 0.9


def test_operating_point_is_the_cheapest_overlapping_share():
    points = [
        {"share": 0.0, "recall": (0.6, 0.55, 0.65)},
        {"share": 0.5, "recall": (0.8, 0.75, 0.86)},
        {"share": 1.0, "recall": (0.9, 0.85, 0.95)},
    ]
    assert router.operating_point(points)["share"] == 0.5
