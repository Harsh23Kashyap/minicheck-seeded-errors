"""Derive the differences and rates that FINDINGS.md quotes, from kept result files only.

No model call and no resampling. Reads results/test-amendment-1/summary.json (seed 0 recalls),
results/test-amendment-3/analysis.json (the AggreFact-CNN minus WiCE gap difference) and
results/crosscheck-validation.json (confusion counts at threshold 0.5), and writes
results/findings-derived.json so that validate/check_claims.py can read every quoted value from a pointer.
Usage: python3 scripts/findings_derived.py
"""
import json
import os

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS = ["AggreFact-CNN", "AggreFact-XSum", "WiCE"]


def load(rel):
    with open(os.path.join(PKG, rel)) as f:
        return json.load(f)


def main():
    summary = load("results/test-amendment-1/summary.json")["seeds"]["0"]["datasets"]
    a3 = load("results/test-amendment-3/analysis.json")["seeds"]["0"]["cnn_minus_wice"]["dataset_level_accepted"]
    confusion = load("results/crosscheck-validation.json")["recomputed"]["scikit_learn"]
    out = {"inputs": ["results/test-amendment-1/summary.json", "results/test-amendment-3/analysis.json",
                      "results/crosscheck-validation.json"], "per_dataset": {}}
    for ds in DATASETS:
        c = confusion[ds]["confusion"]
        supported = c["tp"] + c["fn"]
        out["per_dataset"][ds] = {
            "supported_n": supported,
            "supported_rejected": c["fn"],
            "supported_rejection_rate": c["fn"] / supported,
            "natural_recall": summary[ds]["natural_recall"],
            "seeded_recall": summary[ds]["seeded_recall"],
        }
    cnn, wice = summary["AggreFact-CNN"], summary["WiCE"]
    natural_part = wice["natural_recall"] - cnn["natural_recall"]
    seeded_part = cnn["seeded_recall"] - wice["seeded_recall"]
    out["cnn_minus_wice"] = {
        "gap_difference": a3["point"],
        "natural_recall_part": natural_part,
        "seeded_recall_part": seeded_part,
        "parts_sum": natural_part + seeded_part,
    }
    nat = [summary[d]["natural_recall"] for d in DATASETS]
    see = [summary[d]["seeded_recall"] for d in DATASETS]
    out["range_over_datasets"] = {
        "natural_recall_min": min(nat), "natural_recall_max": max(nat), "natural_recall_span": max(nat) - min(nat),
        "seeded_recall_min": min(see), "seeded_recall_max": max(see), "seeded_recall_span": max(see) - min(see),
    }
    assert abs(out["cnn_minus_wice"]["parts_sum"] - a3["point"]) < 1e-9, "parts do not add to the gap difference"
    with open(os.path.join(PKG, "results/findings-derived.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
