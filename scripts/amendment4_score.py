"""AMENDMENT-4, scoring: the within-document cohort from the full public AggreFact release.

Reads data/aggre_fact_final.csv of github.com/Liyan06/AggreFact @ f0654b2 (every system group, not only
the SOTA subset), keeps cut == test, origin cnndm and xsum. Identical (document, summary) pairs inside
one origin are kept once (lowest csv row); pairs whose copies carry different labels are dropped. The
cohort is every remaining row in a document (cluster, sha1 of the document text as in src/data.py)
that holds at least one label-0 and at least one label-1 row. Gold labels choose the cohort; no score
does.

Scores every cohort row with the sealed scorer (src/scorer.Scorer, float32 on MPS), then for edit
seeds 0 to 4 builds the sealed accepted-only edits (src/pipeline.build_seeded: label-1 rows scored
above 0.5, src/seed.seed_all) and scores them. Rows that are also in the SOTA test file were scored
by the sealed run; their new scores are compared with results/test/base-scores.jsonl.

Writes (refuses to overwrite): results/test-amendment-4/cohort.jsonl (ids, labels, groups, no text),
base-scores.jsonl, seeded-scores-s{0..4}.jsonl, sota-rescore-check.json, score-progress.jsonl;
private/test-a4-seeded-s{0..4}.jsonl (edited claim text stays private).
"""
import csv
import hashlib
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, "../../toolkit")
os.environ.setdefault("NLTK_DATA", "../../cache/nltk_data")

from prt.integrity import append_progress, check_seal, open_new  # noqa: E402

CACHE = os.environ.get("PRT_CACHE", "../../cache")
FULL_CSV = os.path.join(CACHE, "src/Liyan06__AggreFact/data/aggre_fact_final.csv")
FULL_SHA256 = "4dc307ee41129e9fd5dfb3b6b4dfb276b22e60b7bde1a3775941cecdb58dce45"
NAMES = {"cnndm": "AggreFact-CNN", "xsum": "AggreFact-XSum"}
SEEDS = (0, 1, 2, 3, 4)
OUT = "results/test-amendment-4"
SEALS = ("results/freeze.json", "results/freeze-amendment-1.json", "results/freeze-amendment-2.json",
         "results/freeze-amendment-3.json", "results/freeze-amendment-4.json")
RESCORE_TOL = 1e-4


def require_seals(root=ROOT):
    for seal in SEALS:
        if not os.path.exists(os.path.join(root, seal)):
            sys.exit(f"refusing to run: no seal at {seal}")
        changed = check_seal(root, seal)
        if changed:
            sys.exit(f"refusing to run: {seal} broken: " + "; ".join(changed))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cluster_of(doc):
    return hashlib.sha1(doc.encode("utf-8")).hexdigest()[:16]


def load_cohort(path=FULL_CSV):
    """Returns (records with text, counts). Records follow src/data.py's format plus group fields."""
    groups = {}
    with open(path, newline="", encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if row["cut"] != "test" or row["origin"] not in NAMES:
                continue
            groups.setdefault((row["origin"], row["doc"], row["summary"]), []).append((i, row))
    kept, conflicts, duplicates = [], 0, 0
    for (origin, doc, summary), g in groups.items():
        if len({int(r["label"]) for _, r in g}) > 1:
            conflicts += 1
            continue
        duplicates += len(g) - 1
        i, row = min(g, key=lambda x: x[0])
        name = NAMES[origin]
        kept.append({"dataset": name, "split": "test", "uid": f"{name}:full-test:{i}", "csv_row": i,
                     "doc": doc, "claim": summary, "label": int(row["label"]), "cluster": cluster_of(doc),
                     "model_name": row["model_name"], "source_benchmark": row["dataset"]})
    kept.sort(key=lambda r: r["csv_row"])
    labels = {}
    for r in kept:
        labels.setdefault((r["dataset"], r["cluster"]), set()).add(r["label"])
    cohort = [r for r in kept if labels[(r["dataset"], r["cluster"])] == {0, 1}]
    counts = {"conflicting_pairs_dropped": conflicts, "duplicate_rows_dropped": duplicates, "by_dataset": {}}
    for d in NAMES.values():
        rs = [r for r in cohort if r["dataset"] == d]
        counts["by_dataset"][d] = {"test_rows_after_dedupe": sum(r["dataset"] == d for r in kept),
                                   "cohort_rows": len(rs), "cohort_documents": len({r["cluster"] for r in rs}),
                                   "natural_errors": sum(r["label"] == 0 for r in rs),
                                   "supported_claims": sum(r["label"] == 1 for r in rs)}
    return cohort, counts


def mark_sota(cohort, sota_records):
    """Adds sota_uid (the sealed run's uid) to cohort rows whose (document, summary) is in the SOTA test file."""
    index = {(s["dataset"], s["cluster"], s["claim"]): s["uid"] for s in sota_records}
    for r in cohort:
        r["sota_uid"] = index.get((r["dataset"], r["cluster"], r["claim"]))
    return cohort


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def run(root, out_rel, private_dir, scorer, nlp, sota_records, sealed_base, seeds=SEEDS, limit=None, csv_path=FULL_CSV):
    out = os.path.join(root, out_rel)
    os.makedirs(out, exist_ok=True)
    targets = [os.path.join(out, n) for n in ("cohort.jsonl", "base-scores.jsonl", "sota-rescore-check.json")] + \
              [os.path.join(out, f"seeded-scores-s{s}.jsonl") for s in seeds] + \
              [os.path.join(private_dir, f"test-a4-seeded-s{s}.jsonl") for s in seeds]
    for t in targets:
        if os.path.exists(t):
            sys.exit(f"refusing to overwrite existing {t}")
    from src import pipeline
    prog = os.path.join(out, "score-progress.jsonl")
    got = sha256(csv_path)
    append_progress(prog, {"stage": "input", "csv": csv_path, "sha256": got, "expected": FULL_SHA256})
    if csv_path == FULL_CSV and got != FULL_SHA256:
        sys.exit("refusing to run: aggre_fact_final.csv hash differs from the sealed value")
    cohort, counts = load_cohort(csv_path)
    if limit:
        cohort = cohort[:limit]
    mark_sota(cohort, sota_records)
    append_progress(prog, {"stage": "cohort", **counts, "n_scored": len(cohort)})
    with open_new(os.path.join(out, "cohort.jsonl")) as f:
        for r in cohort:
            f.write(json.dumps({k: r[k] for k in ("uid", "dataset", "cluster", "label", "csv_row", "model_name",
                                                  "source_benchmark", "sota_uid")}) + "\n")
    t0 = time.time()
    base = pipeline.score_records(scorer, cohort, prog)
    append_progress(prog, {"stage": "base", "n": len(base), "seconds": round(time.time() - t0, 1)})
    pipeline.write_jsonl(os.path.join(out, "base-scores.jsonl"), base, open_new)
    old = {b["uid"]: b["score"] for b in sealed_base}
    new = {b["uid"]: b["score"] for b in base}
    diffs = [abs(new[r["uid"]] - old[r["sota_uid"]]) for r in cohort if r["sota_uid"] in old]
    check = {"n_compared": len(diffs), "max_abs_diff": max(diffs) if diffs else None,
             "n_above_tolerance": sum(d > RESCORE_TOL for d in diffs), "tolerance": RESCORE_TOL,
             "decision_flips": sum((new[r["uid"]] > 0.5) != (old[r["sota_uid"]] > 0.5) for r in cohort if r["sota_uid"] in old)}
    with open_new(os.path.join(out, "sota-rescore-check.json")) as f:
        json.dump(check, f, indent=1)
    append_progress(prog, {"stage": "sota-rescore-check", **check})
    for sd in seeds:
        seeded = pipeline.build_seeded(cohort, base, nlp, seed=sd)
        with open_new(os.path.join(private_dir, f"test-a4-seeded-s{sd}.jsonl")) as f:
            for s in seeded:
                f.write(json.dumps({k: s[k] for k in ("uid", "source_uid", "dataset", "claim", "edit", "edit_info")}) + "\n")
        t1 = time.time()
        ss = pipeline.score_records(scorer, seeded, prog)
        append_progress(prog, {"stage": f"seeded-s{sd}", "n": len(ss), "seconds": round(time.time() - t1, 1)})
        pipeline.write_jsonl(os.path.join(out, f"seeded-scores-s{sd}.jsonl"), ss, open_new)
    append_progress(prog, {"stage": "done", "seconds": round(time.time() - t0, 1)})
    return check


def main():
    require_seals()
    from src import data, pipeline
    from src.scorer import Scorer
    sota = data.load("AggreFact-CNN", "test") + data.load("AggreFact-XSum", "test")
    sealed_base = read_jsonl(os.path.join(ROOT, "results/test/base-scores.jsonl"))
    scorer = Scorer(pipeline.model_dir())
    nlp = pipeline.nlp_load()
    check = run(ROOT, OUT, os.path.join(ROOT, "private"), scorer, nlp, sota, sealed_base)
    print(json.dumps(check))


if __name__ == "__main__":
    main()
