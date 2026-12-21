"""Sealed test run: reproduction on the three public test sets, then the seeded-versus-natural extension.

Checks the seal before anything runs and refuses to overwrite any output.
Usage: run_test.py [--seeds 0,1,2,3,4] [--n-boot 10000]
"""
import argparse
import json
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, "../../toolkit")
os.environ.setdefault("NLTK_DATA", "../../cache/nltk_data")

from prt.integrity import append_progress, check_seal, open_new  # noqa: E402

REPORTED = {"AggreFact-CNN": 69.9, "AggreFact-XSum": 74.3, "WiCE": 72.2}
REPORTED_MEAN = 72.1
TOL_EACH, TOL_MEAN = 2.0, 1.5
AUDIT_PER_TYPE = 50


def require_seal(root):
    seal = os.path.join(root, "results/freeze.json")
    if not os.path.exists(seal):
        sys.exit("refusing to run: no seal at results/freeze.json")
    changed = check_seal(root)
    if changed:
        sys.exit("refusing to run: sealed files changed: " + "; ".join(changed))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out", default="results/test")
    a = ap.parse_args(argv)
    require_seal(ROOT)
    out = os.path.join(ROOT, a.out)
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite existing {out}")
    os.makedirs(out)
    from src import data, pipeline
    from src.scorer import Scorer
    prog = os.path.join(out, "progress.jsonl")
    recs = data.load_all("test")
    scorer = Scorer(pipeline.model_dir())
    t0 = time.time()
    base = pipeline.score_records(scorer, recs, prog)
    append_progress(prog, {"stage": "base", "seconds": round(time.time() - t0, 1)})
    pipeline.write_jsonl(os.path.join(out, "base-scores.jsonl"), base, open_new)
    nlp = pipeline.nlp_load()
    seeds = [int(s) for s in a.seeds.split(",")]
    summaries = {}
    for sd in seeds:
        seeded = pipeline.build_seeded(recs, base, nlp, seed=sd)
        priv = os.path.join(ROOT, f"private/test-seeded-s{sd}.jsonl")
        with open_new(priv) as f:
            for s in seeded:
                f.write(json.dumps({k: s[k] for k in ("uid", "source_uid", "dataset", "claim", "edit", "edit_info")}) + "\n")
        if sd == seeds[0]:
            rng = random.Random(20261209)
            sheet = []
            for kind in ("number", "date", "entity", "negation"):
                pool = [s for s in seeded if s["edit"] == kind]
                sheet += rng.sample(pool, min(AUDIT_PER_TYPE, len(pool)))
            with open_new(os.path.join(ROOT, "private/audit-sheet.jsonl")) as f:
                for s in sheet:
                    f.write(json.dumps({"uid": s["uid"], "edit": s["edit"], "edit_info": s["edit_info"], "valid_error": None}) + "\n")
        t1 = time.time()
        ss = pipeline.score_records(scorer, seeded, prog)
        append_progress(prog, {"stage": f"seeded-s{sd}", "n": len(ss), "seconds": round(time.time() - t1, 1)})
        pipeline.write_jsonl(os.path.join(out, f"seeded-scores-s{sd}.jsonl"), ss, open_new)
        summaries[sd] = pipeline.analyse(base, ss, data.DATASETS, n_boot=a.n_boot, boot_seed=sd)
    first = summaries[seeds[0]]
    repro = {d: {"ours": round(100 * first["datasets"][d]["bacc"], 2), "reported": REPORTED[d],
                 "within": abs(100 * first["datasets"][d]["bacc"] - REPORTED[d]) <= TOL_EACH} for d in REPORTED}
    mean = 100 * first["avg_bacc"]
    repro["mean"] = {"ours": round(mean, 2), "reported": REPORTED_MEAN, "within": abs(mean - REPORTED_MEAN) <= TOL_MEAN}
    with open_new(os.path.join(out, "reproduction.json")) as f:
        json.dump(repro, f, indent=1)
    with open_new(os.path.join(out, "summary.json")) as f:
        json.dump({"primary_seed": seeds[0], "seeds": {str(k): v for k, v in summaries.items()}}, f, indent=1)
    print(json.dumps({"reproduction": repro, "gap": first["primary_gap"], "ci": first["primary_gap_ci95"]}))


if __name__ == "__main__":
    main()
