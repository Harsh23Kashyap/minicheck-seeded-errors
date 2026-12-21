"""Derive the AMENDMENT-5 cohort rates that FINDINGS.md quotes, from its kept analysis file only.

No model call and no resampling. Reads results/test-amendment-5-analysis/analysis.json and writes
results/findings-derived-amendment-5.json: per dataset, the share of the cohort's supported claims the checker
rejected (the chance baseline for a recall in that cohort) and the seed-0 within-document gap minus the SOTA
dataset-level gap (descriptive; the two come from different cohorts, so no interval is put on it).
Usage: python3 scripts/findings_derived_a5.py
"""
import json
import os

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = "results/test-amendment-5-analysis/analysis.json"


def main():
    with open(os.path.join(PKG, SRC)) as f:
        a5 = json.load(f)
    out = {"inputs": [SRC], "per_dataset": {}}
    for ds, cohort in a5["cohort"].items():
        primary = a5["seeds"]["0"][ds]["all_groups|accepted"]
        rejected = cohort["supported_claims"] - cohort["supported_accepted"]
        out["per_dataset"][ds] = {
            "supported_n": cohort["supported_claims"],
            "supported_rejected": rejected,
            "supported_rejection_rate": rejected / cohort["supported_claims"],
            "within_minus_sota_dataset_gap": primary["gap_doc_weighted"] - primary["reference_sota_dataset_level_gap"],
        }
    with open(os.path.join(PKG, "results/findings-derived-amendment-5.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
