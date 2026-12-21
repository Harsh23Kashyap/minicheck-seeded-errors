import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import pipeline, stats  # noqa: E402


def test_balanced_accuracy():
    assert stats.balanced_accuracy([1, 1, 0, 0], [1, 0, 0, 0]) == 0.75


def test_threshold_is_strict():
    assert stats.predict(0.5) == 0 and stats.predict(0.5001) == 1


def test_wilson_known_value():
    lo, hi = stats.wilson(5, 10)
    assert abs(lo - 0.2366) < 1e-3 and abs(hi - 0.7634) < 1e-3


def test_mills_estimate():
    assert stats.mills_estimate(40, 80, 100) == 50


def test_cluster_bootstrap_keeps_clusters_whole():
    items = [{"cluster": "a", "v": 1}] * 3 + [{"cluster": "b", "v": 0}]
    boot = stats.cluster_bootstrap(items, lambda s: len(s), n_boot=200, seed=1)
    assert set(np.unique(boot)) <= {2, 4, 6}


def test_gap_is_macro_over_datasets():
    items = [
        {"dataset": "A", "kind": "natural", "score": 0.9}, {"dataset": "A", "kind": "seeded", "score": 0.1},
        {"dataset": "B", "kind": "natural", "score": 0.1}, {"dataset": "B", "kind": "seeded", "score": 0.1},
    ]
    assert pipeline.gap_stat(items, ["A", "B"]) == 0.5


def test_gap_natural_weighting():
    items = [
        {"dataset": "A", "kind": "natural", "score": 0.9}, {"dataset": "A", "kind": "seeded", "score": 0.1},
        {"dataset": "B", "kind": "natural", "score": 0.1}, {"dataset": "B", "kind": "natural", "score": 0.1},
        {"dataset": "B", "kind": "natural", "score": 0.1}, {"dataset": "B", "kind": "seeded", "score": 0.1},
    ]
    # A: seeded 1 - natural 0 = 1 (weight 1); B: 1 - 1 = 0 (weight 3)
    assert abs(pipeline.gap_stat(items, ["A", "B"], "natural") - 0.25) < 1e-12
    assert pipeline.gap_stat(items, ["A", "B"], "macro") == 0.5
