"""AMENDMENT-5, scoring: the AMENDMENT-4 design run to the end in a new folder, one stage per process.

Same cohort, scorer, edits and seeds as scripts/amendment4_score.py (its functions are imported, not
copied), written to results/test-amendment-5/ instead of results/test-amendment-4/, which is never
written. Each stage runs in its own process and leaves its outputs only when it has finished, so a
stop loses at most the stage in progress:

  --stage base       cohort.jsonl, base-scores.jsonl, sota-rescore-check.json, a4-base-check.json
  --stage seed --seed N
                     seeded-scores-sN.jsonl (and private/test-a5-seeded-sN.jsonl, the edited text);
                     for N in 0 and 1 also a4-seed-check-sN.json, a comparison with the AMENDMENT-4
                     first outputs of the same seed

Every output goes to a temporary name and is then hard-linked to its final name, which fails if the
final name exists, so no first output is overwritten. A stage whose outputs all exist exits 0 and
says so. Progress lines go to results/test-amendment-5/score-progress.jsonl.
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, "../../toolkit")
os.environ.setdefault("NLTK_DATA", "../../cache/nltk_data")

from prt.integrity import append_progress, check_seal  # noqa: E402
from scripts import amendment4_score as a4  # noqa: E402

OUT = "results/test-amendment-5"
A4_OUT = "results/test-amendment-4"
SEALS = a4.SEALS + ("results/freeze-amendment-5.json",)
SEEDS = a4.SEEDS
A4_COMPLETE_SEEDS = (0, 1)


def require_seals(root=ROOT):
    for seal in SEALS:
        if not os.path.exists(os.path.join(root, seal)):
            sys.exit(f"refusing to run: no seal at {seal}")
        changed = check_seal(root, seal)
        if changed:
            sys.exit(f"refusing to run: {seal} broken: " + "; ".join(changed))


def write_once(path, text):
    """Writes text to path through a temporary file; refuses if path exists."""
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "x") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(tmp, path)
    finally:
        os.remove(tmp)


def jsonl(rows):
    return "".join(json.dumps(r) + "\n" for r in rows)


def compare(new_rows, old_rows, tol=a4.RESCORE_TOL):
    """Same-checkpoint comparison by uid: count, largest absolute difference, rows above tol, decision flips."""
    old = {r["uid"]: r["score"] for r in old_rows}
    new = {r["uid"]: r["score"] for r in new_rows}
    shared = sorted(set(old) & set(new))
    diffs = [abs(new[u] - old[u]) for u in shared]
    return {"n_new": len(new), "n_old": len(old), "n_compared": len(shared),
            "only_new": len(set(new) - set(old)), "only_old": len(set(old) - set(new)),
            "max_abs_diff": max(diffs) if diffs else None, "n_above_tolerance": sum(d > tol for d in diffs),
            "tolerance": tol, "decision_flips": sum((new[u] > 0.5) != (old[u] > 0.5) for u in shared)}


def stage_base(root, out, prog, scorer, sota_records, sealed_base, csv_path=a4.FULL_CSV, limit=None):
    from src import pipeline
    names = ("cohort.jsonl", "base-scores.jsonl", "sota-rescore-check.json", "a4-base-check.json")
    if all(os.path.exists(os.path.join(out, n)) for n in names):
        append_progress(prog, {"stage": "base", "skipped": "outputs exist"})
        return None
    for n in names:
        if os.path.exists(os.path.join(out, n)):
            sys.exit(f"refusing to run: {n} exists but the base stage is incomplete; record it in an amendment")
    got = a4.sha256(csv_path)
    append_progress(prog, {"stage": "input", "csv": csv_path, "sha256": got, "expected": a4.FULL_SHA256})
    if csv_path == a4.FULL_CSV and got != a4.FULL_SHA256:
        sys.exit("refusing to run: aggre_fact_final.csv hash differs from the sealed value")
    cohort, counts = a4.load_cohort(csv_path)
    if limit:
        cohort = cohort[:limit]
    a4.mark_sota(cohort, sota_records)
    append_progress(prog, {"stage": "cohort", **counts, "n_scored": len(cohort)})
    t0 = time.time()
    base = pipeline.score_records(scorer, cohort, prog)
    append_progress(prog, {"stage": "base", "n": len(base), "seconds": round(time.time() - t0, 1)})
    old = {b["uid"]: b["score"] for b in sealed_base}
    new = {b["uid"]: b["score"] for b in base}
    diffs = [abs(new[r["uid"]] - old[r["sota_uid"]]) for r in cohort if r["sota_uid"] in old]
    check = {"n_compared": len(diffs), "max_abs_diff": max(diffs) if diffs else None,
             "n_above_tolerance": sum(d > a4.RESCORE_TOL for d in diffs), "tolerance": a4.RESCORE_TOL,
             "decision_flips": sum((new[r["uid"]] > 0.5) != (old[r["sota_uid"]] > 0.5) for r in cohort if r["sota_uid"] in old)}
    a4_base = os.path.join(root, A4_OUT, "base-scores.jsonl")
    a4check = compare(base, a4.read_jsonl(a4_base)) if os.path.exists(a4_base) else {"missing": a4_base}
    keys = ("uid", "dataset", "cluster", "label", "csv_row", "model_name", "source_benchmark", "sota_uid")
    write_once(os.path.join(out, "cohort.jsonl"), jsonl({k: r[k] for k in keys} for r in cohort))
    write_once(os.path.join(out, "base-scores.jsonl"), jsonl(base))
    write_once(os.path.join(out, "sota-rescore-check.json"), json.dumps(check, indent=1))
    write_once(os.path.join(out, "a4-base-check.json"), json.dumps(a4check, indent=1))
    append_progress(prog, {"stage": "sota-rescore-check", **check})
    append_progress(prog, {"stage": "a4-base-check", **a4check})
    return check


def stage_seed(root, out, private_dir, prog, scorer, nlp, sd, csv_path=a4.FULL_CSV, limit=None):
    from src import pipeline
    final = os.path.join(out, f"seeded-scores-s{sd}.jsonl")
    text_path = os.path.join(private_dir, f"test-a5-seeded-s{sd}.jsonl")
    check_path = os.path.join(out, f"a4-seed-check-s{sd}.json") if sd in A4_COMPLETE_SEEDS else None
    wanted = [final, text_path] + ([check_path] if check_path else [])
    if all(os.path.exists(p) for p in wanted):
        append_progress(prog, {"stage": f"seeded-s{sd}", "skipped": "outputs exist"})
        return None
    for p in wanted:
        if os.path.exists(p):
            sys.exit(f"refusing to run: {p} exists but seed {sd} is incomplete; record it in an amendment")
    base_path = os.path.join(out, "base-scores.jsonl")
    if not os.path.exists(base_path):
        sys.exit("refusing to run: the base stage has not finished")
    base = a4.read_jsonl(base_path)
    ids = [r["uid"] for r in a4.read_jsonl(os.path.join(out, "cohort.jsonl"))]
    cohort, _ = a4.load_cohort(csv_path)
    if limit:
        cohort = cohort[:limit]
    if [r["uid"] for r in cohort] != ids:
        sys.exit("refusing to run: rebuilt cohort differs from cohort.jsonl")
    seeded = pipeline.build_seeded(cohort, base, nlp, seed=sd)
    append_progress(prog, {"stage": f"seeded-s{sd}-built", "n": len(seeded)})
    t1 = time.time()
    ss = pipeline.score_records(scorer, seeded, prog)
    append_progress(prog, {"stage": f"seeded-s{sd}", "n": len(ss), "seconds": round(time.time() - t1, 1)})
    keys = ("uid", "source_uid", "dataset", "claim", "edit", "edit_info")
    write_once(text_path, jsonl({k: s[k] for k in keys} for s in seeded))
    if check_path:
        old_path = os.path.join(root, A4_OUT, f"seeded-scores-s{sd}.jsonl")
        chk = compare(ss, a4.read_jsonl(old_path)) if os.path.exists(old_path) else {"missing": old_path}
        write_once(check_path, json.dumps(chk, indent=1))
        append_progress(prog, {"stage": f"a4-seed-check-s{sd}", **chk})
    write_once(final, jsonl(ss))
    return len(ss)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("base", "seed"), required=True)
    ap.add_argument("--seed", type=int, choices=SEEDS)
    args = ap.parse_args()
    if args.stage == "seed" and args.seed is None:
        sys.exit("--stage seed needs --seed")
    require_seals()
    from src import data, pipeline
    from src.scorer import Scorer
    out = os.path.join(ROOT, OUT)
    os.makedirs(out, exist_ok=True)
    prog = os.path.join(out, "score-progress.jsonl")
    append_progress(prog, {"stage": "process-start", "args": vars(args), "pid": os.getpid(),
                           "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    scorer = Scorer(pipeline.model_dir())
    if args.stage == "base":
        sota = data.load("AggreFact-CNN", "test") + data.load("AggreFact-XSum", "test")
        sealed_base = a4.read_jsonl(os.path.join(ROOT, "results/test/base-scores.jsonl"))
        print(json.dumps(stage_base(ROOT, out, prog, scorer, sota, sealed_base)))
    else:
        print(json.dumps(stage_seed(ROOT, out, os.path.join(ROOT, "private"), prog, scorer, pipeline.nlp_load(), args.seed)))
    append_progress(prog, {"stage": "process-end", "args": vars(args), "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")})


if __name__ == "__main__":
    main()
