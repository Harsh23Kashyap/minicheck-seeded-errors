"""AMENDMENT-1: analysis of the sealed test run's kept score files, with no new scoring.

The sealed run (attempt 2) wrote every score file and then crashed at json.dump(repro) in
scripts/run_test.py line 84, because the "within" flags were numpy.bool_. This script reads
results/test/*.jsonl read-only, calls the sealed src/pipeline.analyse with the same arguments
(n_boot 10,000, boot_seed equal to the edit seed), casts every numpy value to a plain Python
type and writes into a new directory. Seeds run in parallel processes; each is deterministic.

Usage: analyse_amendment1.py [--src results/test] [--out results/test-amendment-1] [--n-boot 10000]
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, "../../toolkit")

from prt.integrity import append_progress, check_seal, open_new  # noqa: E402

REPORTED = {"AggreFact-CNN": 69.9, "AggreFact-XSum": 74.3, "WiCE": 72.2}
REPORTED_MEAN = 72.1
TOL_EACH, TOL_MEAN = 2.0, 1.5
SEEDS = (0, 1, 2, 3, 4)


def plain(x):
    """Recursively cast numpy scalars and tuples to JSON-safe Python types; non-finite floats become None."""
    import numpy as np
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return x if math.isfinite(x) else None
    return x


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def one_seed(args):
    src, sd, n_boot = args
    from src import data, pipeline
    base = read_jsonl(os.path.join(src, "base-scores.jsonl"))
    seeded = read_jsonl(os.path.join(src, f"seeded-scores-s{sd}.jsonl"))
    t0 = time.time()
    out = pipeline.analyse(base, seeded, data.DATASETS, n_boot=n_boot, boot_seed=sd)
    return sd, plain(out), round(time.time() - t0, 1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="results/test")
    ap.add_argument("--out", default="results/test-amendment-1")
    ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args(argv)
    changed = check_seal(ROOT)
    if changed:
        sys.exit("refusing to run: sealed files changed: " + "; ".join(changed))
    amend_seal = os.path.join(ROOT, "results/freeze-amendment-1.json")
    if not os.path.exists(amend_seal):
        sys.exit("refusing to run: no amendment seal at results/freeze-amendment-1.json")
    changed = check_seal(ROOT, "results/freeze-amendment-1.json")
    if changed:
        sys.exit("refusing to run: amendment files changed: " + "; ".join(changed))
    src = os.path.join(ROOT, a.src)
    out = os.path.join(ROOT, a.out)
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite existing {out}")
    os.makedirs(out)
    inputs = ["base-scores.jsonl"] + [f"seeded-scores-s{s}.jsonl" for s in SEEDS]
    prog = os.path.join(out, "progress.jsonl")
    append_progress(prog, {"stage": "inputs", "sha256": {n: sha256(os.path.join(src, n)) for n in inputs}})
    summaries = {}
    with cf.ProcessPoolExecutor(max_workers=len(SEEDS)) as ex:
        for sd, summ, secs in ex.map(one_seed, [(src, s, a.n_boot) for s in SEEDS]):
            summaries[sd] = summ
            append_progress(prog, {"stage": f"analyse-s{sd}", "seconds": secs})
    first = summaries[SEEDS[0]]
    repro = {}
    for d, rep in REPORTED.items():
        ours = 100 * first["datasets"][d]["bacc"]
        repro[d] = {"ours": round(ours, 2), "reported": rep, "diff": round(ours - rep, 2), "within": bool(abs(ours - rep) <= TOL_EACH)}
    mean = 100 * first["avg_bacc"]
    repro["mean"] = {"ours": round(mean, 2), "reported": REPORTED_MEAN, "diff": round(mean - REPORTED_MEAN, 2),
                     "within": bool(abs(mean - REPORTED_MEAN) <= TOL_MEAN)}
    with open_new(os.path.join(out, "reproduction.json")) as f:
        json.dump(repro, f, indent=1)
    gaps = [summaries[s]["primary_gap"] for s in SEEDS]
    spread = {"gaps": gaps, "min": min(gaps), "max": max(gaps), "mean": sum(gaps) / len(gaps)}
    with open_new(os.path.join(out, "summary.json")) as f:
        json.dump({"primary_seed": SEEDS[0], "seed_spread": spread, "seeds": {str(k): v for k, v in summaries.items()}}, f, indent=1)
    print(json.dumps({"reproduction": repro, "gap": first["primary_gap"], "ci": first["primary_gap_ci95"], "seed_spread": spread}))


if __name__ == "__main__":
    main()
