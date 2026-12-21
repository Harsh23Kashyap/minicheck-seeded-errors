"""AMENDMENT-4, analysis: the within-document gap on the full-release cohort scored by amendment4_score.py.

For each edit seed 0 to 4 and dataset (AggreFact-CNN, AggreFact-XSum), the within-document gap of the
sealed AMENDMENT-3 code (scripts/analyse_amendment3.within_gap: document-weighted and pooled, 10,000
resamples of the overlap documents, numpy default_rng([edit seed, dataset index, stratum index])) in
three strata: all system groups (primary), rows not in the SOTA test file (held out from every earlier
run), rows in the SOTA test file. Entity-excluded edits get the same for all system groups. The verdict
uses the AMENDMENT-3 rule against the sealed SOTA dataset-level accepted-only gap of the same seed
(results/test-amendment-2/analysis.json).

Usage: analyse_amendment4.py [--in results/test-amendment-4] [--out results/test-amendment-4-analysis]
Writes (refuses to overwrite): <out>/analysis.json, <out>/progress.jsonl.
"""
import argparse
import hashlib
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, "../../toolkit")

from prt.integrity import append_progress, check_seal, open_new  # noqa: E402
from scripts import analyse_amendment2 as a2  # noqa: E402
from scripts import analyse_amendment3 as a3  # noqa: E402

SEEDS = (0, 1, 2, 3, 4)
DATASETS = ("AggreFact-CNN", "AggreFact-XSum")
STRATA = ("all_groups", "not_in_sota_file", "in_sota_file")
SEALS = ("results/freeze.json", "results/freeze-amendment-1.json", "results/freeze-amendment-2.json",
         "results/freeze-amendment-3.json", "results/freeze-amendment-4.json")


def require_seals():
    for seal in SEALS:
        if not os.path.exists(os.path.join(ROOT, seal)):
            sys.exit(f"refusing to run: no seal at {seal}")
        changed = check_seal(ROOT, seal)
        if changed:
            sys.exit(f"refusing to run: {seal} broken: " + "; ".join(changed))


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def in_stratum(row, stratum):
    if stratum == "all_groups":
        return True
    return (row["sota_uid"] is None) == (stratum == "not_in_sota_file")


def analyse(cohort, base, seeded_by_seed, ref_gaps):
    """cohort, base: lists of dicts; seeded_by_seed: {seed: list}; ref_gaps: {seed: {dataset: gap}}."""
    meta = {r["uid"]: r for r in cohort}
    natural_all = [dict(b, kind="natural") for b in base if b["label"] == 0]
    result = {"n_boot": a3.N_BOOT, "threshold": a2.T,
              "floor": {"documents": a3.FLOOR_DOCS, "natural_errors": a3.FLOOR_ITEMS, "seeded_edits": a3.FLOOR_ITEMS},
              "cohort": {}, "seeds": {}}
    for d in DATASETS:
        rs = [r for r in cohort if r["dataset"] == d]
        result["cohort"][d] = {"rows": len(rs), "documents": len({r["cluster"] for r in rs}),
                               "natural_errors": sum(r["label"] == 0 for r in rs),
                               "supported_claims": sum(r["label"] == 1 for r in rs),
                               "rows_in_sota_file": sum(r["sota_uid"] is not None for r in rs),
                               "supported_accepted": sum(b["label"] == 1 and a2.caught(b["score"]) == 0 for b in base if b["dataset"] == d)}
    for sd in SEEDS:
        seeded = seeded_by_seed[sd]
        rec = {}
        for j, d in enumerate(DATASETS):
            rec[d] = {}
            for k, stratum in enumerate(STRATA):
                nat = [n for n in natural_all if n["dataset"] == d and in_stratum(meta[n["uid"]], stratum)]
                arms = {"accepted": [s for s in seeded if s["dataset"] == d and in_stratum(meta[s["source_uid"]], stratum)]}
                if stratum == "all_groups":
                    arms["accepted_entity_excluded"] = [s for s in arms["accepted"] if s["edit"] != "entity"]
                for name, sed in arms.items():
                    e = a3.within_gap(nat, sed, [sd, j, k] if name == "accepted" else [sd, j, k, 1])
                    e.pop("_boot")
                    e["reference_sota_dataset_level_gap"] = ref_gaps[sd][d]
                    e["verdict"] = a3.verdict(e, ref_gaps[sd][d])
                    e["edit_types"] = {t: sum(s["edit"] == t for s in sed) for t in ("number", "date", "entity", "negation")}
                    rec[d][f"{stratum}|{name}"] = e
        result["seeds"][str(sd)] = rec
    stable = {}
    for d in DATASETS:
        for key in result["seeds"]["0"][d]:
            vs = [result["seeds"][str(s)][d][key]["verdict"] for s in SEEDS]
            gs = [result["seeds"][str(s)][d][key]["gap_doc_weighted"] for s in SEEDS]
            gs = [g for g in gs if g is not None]
            stable[f"{d}|{key}"] = {"verdicts": vs, "same_verdict_all_seeds": len(set(vs)) == 1,
                                    "gap_min": min(gs) if gs else None, "gap_max": max(gs) if gs else None}
    result["seed_stability"] = stable
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="results/test-amendment-4")
    ap.add_argument("--out", default="results/test-amendment-4-analysis")
    args = ap.parse_args()
    require_seals()
    inp = args.inp if os.path.isabs(args.inp) else os.path.join(ROOT, args.inp)
    out = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    target = os.path.join(out, "analysis.json")
    if os.path.exists(target):
        sys.exit(f"refusing to overwrite existing {target}")
    os.makedirs(out, exist_ok=True)
    prog = os.path.join(out, "progress.jsonl")
    t0 = time.time()
    files = ["cohort.jsonl", "base-scores.jsonl", "sota-rescore-check.json"] + [f"seeded-scores-s{s}.jsonl" for s in SEEDS]
    hashes = {f: sha256(os.path.join(inp, f)) for f in files}
    ref_path = os.path.join(ROOT, "results/test-amendment-2/analysis.json")
    hashes["results/test-amendment-2/analysis.json"] = sha256(ref_path)
    append_progress(prog, {"stage": "inputs", "sha256": hashes})
    a2r = json.load(open(ref_path))
    ref = {sd: {d: a2r["seeds"][str(sd)]["per_dataset"][d]["accepted_gap"] for d in DATASETS} for sd in SEEDS}
    result = analyse(read_jsonl(os.path.join(inp, "cohort.jsonl")), read_jsonl(os.path.join(inp, "base-scores.jsonl")),
                     {sd: read_jsonl(os.path.join(inp, f"seeded-scores-s{sd}.jsonl")) for sd in SEEDS}, ref)
    result["inputs"] = hashes
    result["sota_rescore_check"] = json.load(open(os.path.join(inp, "sota-rescore-check.json")))
    with open_new(target) as f:
        json.dump(a2.plain(result), f, indent=1)
    append_progress(prog, {"stage": "done", "seconds": round(time.time() - t0, 1)})
    s0 = result["seeds"]["0"]
    print(json.dumps(a2.plain({d: {k: {x: s0[d][k][x] for x in ("overlap_documents", "natural_errors", "seeded_edits",
                                                                  "gap_doc_weighted", "gap_doc_weighted_ci95", "gap_pooled", "verdict")}
                                    for k in s0[d]} for d in DATASETS}), indent=1))


if __name__ == "__main__":
    main()
