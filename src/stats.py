"""Balanced accuracy, Wilson intervals, document-cluster bootstrap and the error-seeding estimator."""
import math
from collections import defaultdict

import numpy as np

THRESHOLD = 0.5


def predict(score, t=THRESHOLD):
    return 1 if score > t else 0


def balanced_accuracy(labels, preds):
    labels, preds = np.asarray(labels), np.asarray(preds)
    pos, neg = labels == 1, labels == 0
    tpr = (preds[pos] == 1).mean() if pos.any() else float("nan")
    tnr = (preds[neg] == 0).mean() if neg.any() else float("nan")
    return 0.5 * (tpr + tnr)


def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (mid - half, mid + half)


def mills_estimate(nat_caught, seeded_caught, seeded_total):
    """Error-seeding estimate of the total number of natural errors: caught natural / seeded catch rate."""
    if seeded_caught == 0:
        return float("inf")
    return nat_caught * seeded_total / seeded_caught


def cluster_bootstrap(items, stat, n_boot=2000, seed=0):
    """items: list of dicts with a 'cluster' key. stat(list_of_items) -> float. Returns the bootstrap array."""
    groups = defaultdict(list)
    for it in items:
        groups[it["cluster"]].append(it)
    keys = sorted(groups)
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(keys), len(keys))
        sample = [it for i in pick for it in groups[keys[i]]]
        out[b] = stat(sample)
    return out


def percentile_ci(arr, level=0.95):
    arr = arr[np.isfinite(arr)]
    lo, hi = np.percentile(arr, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return float(lo), float(hi)
