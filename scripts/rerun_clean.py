"""Clean rerun of every method and control of the sealed test run, into a new directory.

Repeats scripts/run_test.py step for step with the same sealed src/ code, edit seeds 0 to 4 and
audit-sheet draw, then runs the sealed AMENDMENT-1 analysis (scripts/analyse_amendment1.py) on
the new score files. Differences from run_test.py, all in output paths only: score files go to
results/rerun/test/, seeded claim texts and the audit sheet go to private/rerun/ (run_test.py
writes them to private/ and refuses to overwrite the first run's copies), and the summary is
written by the amendment script, which casts numpy values (the first run crashed there).

Run it from a fresh environment with caches off; scripts/rerun_launch.sh sets that up.
Usage: rerun_clean.py [--out results/rerun/test] [--private private/rerun]
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, "../../toolkit")
os.environ.setdefault("NLTK_DATA", "../../cache/nltk_data")

from prt.integrity import append_progress, check_seal, open_new  # noqa: E402

AUDIT_PER_TYPE = 50
SEEDS = (0, 1, 2, 3, 4)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/rerun/test")
    ap.add_argument("--private", default="private/rerun")
    a = ap.parse_args(argv)
    for seal in ("results/freeze.json", "results/freeze-amendment-1.json"):
        changed = check_seal(ROOT, seal)
        if changed:
            sys.exit(f"refusing to run: files sealed in {seal} changed: " + "; ".join(changed))
    out = os.path.join(ROOT, a.out)
    priv = os.path.join(ROOT, a.private)
    for d in (out, priv):
        if os.path.exists(d):
            sys.exit(f"refusing to overwrite existing {d}")
    os.makedirs(out)
    os.makedirs(priv)
    from src import data, pipeline
    from src.scorer import Scorer
    prog = os.path.join(out, "progress.jsonl")
    append_progress(prog, {"stage": "env", "python": sys.executable, "pycache_off": sys.dont_write_bytecode,
                           "hf_offline": os.environ.get("HF_HUB_OFFLINE"), "hf_home": os.environ.get("HF_HOME")})
    recs = data.load_all("test")
    scorer = Scorer(pipeline.model_dir())
    t0 = time.time()
    base = pipeline.score_records(scorer, recs, prog)
    append_progress(prog, {"stage": "base", "seconds": round(time.time() - t0, 1)})
    pipeline.write_jsonl(os.path.join(out, "base-scores.jsonl"), base, open_new)
    nlp = pipeline.nlp_load()
    for sd in SEEDS:
        seeded = pipeline.build_seeded(recs, base, nlp, seed=sd)
        with open_new(os.path.join(priv, f"test-seeded-s{sd}.jsonl")) as f:
            for s in seeded:
                f.write(json.dumps({k: s[k] for k in ("uid", "source_uid", "dataset", "claim", "edit", "edit_info")}) + "\n")
        if sd == SEEDS[0]:
            rng = random.Random(20261209)
            sheet = []
            for kind in ("number", "date", "entity", "negation"):
                pool = [s for s in seeded if s["edit"] == kind]
                sheet += rng.sample(pool, min(AUDIT_PER_TYPE, len(pool)))
            with open_new(os.path.join(priv, "audit-sheet.jsonl")) as f:
                for s in sheet:
                    f.write(json.dumps({"uid": s["uid"], "edit": s["edit"], "edit_info": s["edit_info"], "valid_error": None}) + "\n")
        t1 = time.time()
        ss = pipeline.score_records(scorer, seeded, prog)
        append_progress(prog, {"stage": f"seeded-s{sd}", "n": len(ss), "seconds": round(time.time() - t1, 1)})
        pipeline.write_jsonl(os.path.join(out, f"seeded-scores-s{sd}.jsonl"), ss, open_new)
    del scorer
    rel_out = os.path.relpath(out, ROOT)
    cmd = [sys.executable, os.path.join(ROOT, "scripts/analyse_amendment1.py"), "--src", rel_out, "--out", rel_out + "-amendment-1"]
    append_progress(prog, {"stage": "analysis", "cmd": cmd})
    r = subprocess.run(cmd, cwd=ROOT)
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
