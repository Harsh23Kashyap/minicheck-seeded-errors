"""Discriminating-power check on the development slice (before the seal). Reads results/dev/, writes results/dev/power.json."""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, "../../toolkit")
from prt.integrity import open_new  # noqa: E402
from src import data, pipeline, stats  # noqa: E402

DEV = os.path.join(ROOT, "results/dev")
TEST_N = {"AggreFact-CNN": (559, 57), "AggreFact-XSum": (558, 273), "WiCE": (358, 247)}
PAPER = {"AggreFact-CNN": 69.9, "AggreFact-XSum": 74.3, "WiCE": 72.2}


def load(name):
    with open(os.path.join(DEV, name)) as f:
        return [json.loads(line) for line in f]


def main():
    base, seeded = load("base-scores.jsonl"), load("seeded-scores.jsonl")
    res = pipeline.analyse(base, seeded, data.DATASETS, n_boot=4000, boot_seed=1)
    nat_dev = {d: res["datasets"][d]["n_unsupported"] for d in data.DATASETS}
    sed_dev = {d: res["datasets"][d]["seeded_n"] for d in data.DATASETS}
    sup_dev = {d: res["datasets"][d]["n"] - nat_dev[d] for d in data.DATASETS}
    # Projected test variance per dataset: dev bootstrap variance of each arm, scaled by the arm's size ratio
    # (natural arm by natural-error counts, seeded arm by supported-claim counts).
    items = [dict(i, kind="natural") for i in base if i["label"] == 0] + [dict(i, kind="seeded") for i in seeded]
    per = {}
    for d in data.DATASETS:
        sub = [i for i in items if i["dataset"] == d]
        rec = lambda s, k: float(np.mean([stats.predict(i["score"]) == 0 for i in s if i["kind"] == k])) if any(i["kind"] == k for i in s) else float("nan")
        bn = stats.cluster_bootstrap([i for i in sub if i["kind"] == "natural"], lambda s: rec(s, "natural"), 4000, 3)
        bs = stats.cluster_bootstrap([i for i in sub if i["kind"] == "seeded"], lambda s: rec(s, "seeded"), 4000, 4)
        sup_test = TEST_N[d][0] - TEST_N[d][1]
        var_test = np.nanvar(bn) * nat_dev[d] / TEST_N[d][1] + np.nanvar(bs) * sup_dev[d] / sup_test
        per[d] = {"dev_natural_sd": float(np.nanstd(bn)), "dev_seeded_sd": float(np.nanstd(bs)),
                  "dev_natural_n": nat_dev[d], "dev_seeded_n": sed_dev[d], "projected_test_var": float(var_test)}
    w_test = {d: TEST_N[d][1] / sum(v[1] for v in TEST_N.values()) for d in data.DATASETS}
    proj = {"macro": float(np.sqrt(sum(per[d]["projected_test_var"] for d in data.DATASETS) / len(data.DATASETS) ** 2)),
            "natural": float(np.sqrt(sum(w_test[d] ** 2 * per[d]["projected_test_var"] for d in data.DATASETS)))}
    se_dev = res["primary_gap_boot_sd"]
    se_test = proj[pipeline.PRIMARY_GAP]
    pairs = {}
    for a, b in (("AggreFact-XSum", "AggreFact-CNN"), ("AggreFact-XSum", "WiCE"), ("WiCE", "AggreFact-CNN")):
        sub = [i for i in base if i["dataset"] in (a, b)]

        def diff(s, a=a, b=b):
            def bacc(d):
                x = [i for i in s if i["dataset"] == d]
                return stats.balanced_accuracy([i["label"] for i in x], [stats.predict(i["score"]) for i in x])
            return bacc(a) - bacc(b)
        arr = stats.cluster_bootstrap(sub, diff, 2000, 2)
        pairs[f"{a} minus {b}"] = {"paper": round(PAPER[a] - PAPER[b], 1), "dev": round(100 * diff(sub), 2),
                                   "dev_ci95": [round(100 * v, 2) for v in stats.percentile_ci(arr)]}
    out = {"primary_weighting": pipeline.PRIMARY_GAP, "dev_gap": res["primary_gap"], "dev_gap_ci95": res["primary_gap_ci95"], "dev_gap_se": se_dev,
           "projected_test_se": se_test, "mde_80pct_power": 2.8 * se_test,
           "equivalence_margin": 0.05, "tie_resolvable": 1.96 * se_test < 0.05,
           "by_weighting": {w: {"dev_gap": res[f"gap_{w}"], "dev_gap_ci95": res[f"gap_{w}_ci95"], "dev_gap_se": res[f"gap_{w}_boot_sd"],
                                "projected_test_se": proj[w], "mde_80pct_power": 2.8 * proj[w], "tie_resolvable": 1.96 * proj[w] < 0.05}
                            for w in ("macro", "natural")},
           "per_dataset": per, "test_weights_natural": w_test,
           "dataset_bacc_ordering": pairs,
           "dev_bacc": {d: res["datasets"][d]["bacc"] for d in data.DATASETS},
           "dev_bacc_ci95": {d: res["datasets"][d]["bacc_ci95"] for d in data.DATASETS},
           "types": res["types"], "misses": res["misses"]}
    with open_new(os.path.join(DEV, "power.json")) as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
