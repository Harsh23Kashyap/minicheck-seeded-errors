"""Secondary 4: audit validity per edit type (Wilson 95%) and the primary gap with low-validity types dropped.

Reads private/audit-sheet-marked.jsonl (the blind audit) and the kept seed-0 score files; writes
results/audit-sensitivity.json (counts only, no claim text). Uses the sealed pipeline.gap_stat and
stats.cluster_bootstrap with the primary settings (10,000 resamples, bootstrap seed 0).
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, "../../toolkit")
from prt.integrity import check_seal, open_new  # noqa: E402
from src import data, pipeline, stats  # noqa: E402

THRESHOLD_VALIDITY = 0.80


def read(path):
    with open(os.path.join(ROOT, path)) as f:
        return [json.loads(line) for line in f]


def main():
    if check_seal(ROOT):
        sys.exit("sealed files changed")
    audit = read("private/audit-sheet-marked.jsonl")
    validity = {}
    for kind in ("number", "date", "entity", "negation"):
        rows = [r for r in audit if r["edit"] == kind]
        k = sum(bool(r["valid_error"]) for r in rows)
        b_valid = sum(r["borderline"] and r["valid_error"] for r in rows)
        b_invalid = sum(r["borderline"] and not r["valid_error"] for r in rows)
        validity[kind] = {"n": len(rows), "valid": k, "share": k / len(rows), "wilson95": list(stats.wilson(k, len(rows))),
                          "borderline_valid": b_valid, "borderline_invalid": b_invalid,
                          "share_range_if_borderline_flipped": [(k - b_valid) / len(rows), (k + b_invalid) / len(rows)]}
    dropped = [k for k, v in validity.items() if v["share"] < THRESHOLD_VALIDITY]
    base = read("results/test/base-scores.jsonl")
    seeded = read("results/test/seeded-scores-s0.jsonl")
    natural = [dict(i, kind="natural") for i in base if i["label"] == 0]
    kept = [dict(i, kind="seeded") for i in seeded if i["edit"] not in dropped]
    items = natural + kept
    out = {"auditor": "stage agent (Claude), blind to checker scores; not a human audit", "validity": validity,
           "rule": "drop any type with audit validity below 0.80", "dropped": dropped, "seed": 0, "n_boot": 10000}
    for w in ("macro", "natural"):
        boot = stats.cluster_bootstrap(items, lambda s, w=w: pipeline.gap_stat(s, data.DATASETS, w), 10000, 0)
        out[f"gap_{w}_without_dropped"] = pipeline.gap_stat(items, data.DATASETS, w)
        out[f"gap_{w}_without_dropped_ci95"] = list(stats.percentile_ci(boot))
    per = {}
    for d in data.DATASETS:
        nat = [i for i in natural if i["dataset"] == d]
        sd = [i for i in kept if i["dataset"] == d]
        rn = sum(stats.predict(i["score"]) == 0 for i in nat) / len(nat)
        rs = sum(stats.predict(i["score"]) == 0 for i in sd) / len(sd)
        per[d] = {"natural_n": len(nat), "seeded_n": len(sd), "gap": rs - rn}
    out["per_dataset_without_dropped"] = per
    with open_new(os.path.join(ROOT, "results/audit-sensitivity.json")) as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: out[k] for k in ("dropped", "gap_macro_without_dropped", "gap_macro_without_dropped_ci95",
                                           "gap_natural_without_dropped", "gap_natural_without_dropped_ci95")}))


if __name__ == "__main__":
    main()
