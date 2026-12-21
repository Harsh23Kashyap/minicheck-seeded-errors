"""Compare the clean rerun (results/rerun/) with the first run by the PROTOCOL.md rerun rules.

PROTOCOL.md, Rerun tolerance: every base score within 1e-4 absolute and the primary gap within
0.5 points. This script applies the 1e-4 rule to the seeded scores as well, requires identities
(uids, labels, datasets, clusters, chunk counts, edit membership, audit-sheet draw) to match
exactly, and every other summary value within 0.5 points (0.005). It imports nothing from src/
or scripts/ and writes results/rerun.json once (refuses to overwrite).

Usage: compare_rerun.py [--first results/test] [--first-summary results/test-amendment-1]
                        [--rerun results/rerun/test] [--rerun-summary results/rerun/test-amendment-1]
                        [--rerun-private private/rerun] [--receipt results/rerun-receipt.json.gz]
                        [--venv <default: read from the rerun's progress.jsonl>] [--launcher scripts/rerun_launch.sh]
                        [--launch-log results/logs/rerun-launch.log] [--prior-log <log of a failed attempt> ...]
"""
import argparse
import gzip
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = (0, 1, 2, 3, 4)
SCORE_TOL = 1e-4
GAP_TOL = 0.005
IDENTITY = ("uid", "dataset", "cluster", "label", "n_chunks", "edit", "source_uid")


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def flatten(x, prefix=""):
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            out.update(flatten(v, f"{prefix}.{k}" if prefix else str(k)))
        return out
    if isinstance(x, list):
        out = {}
        for i, v in enumerate(x):
            out.update(flatten(v, f"{prefix}[{i}]"))
        return out
    return {prefix: x}


def compare_scores(name, a, b, diffs, stats):
    if len(a) != len(b):
        diffs.append({"field": name, "kind": "row count", "first": len(a), "rerun": len(b)})
        return
    worst = 0.0
    for i, (ra, rb) in enumerate(zip(a, b)):
        for k in IDENTITY:
            if ra.get(k) != rb.get(k):
                diffs.append({"field": f"{name}[{i}].{k}", "first": ra.get(k), "rerun": rb.get(k)})
        d = abs(ra["score"] - rb["score"])
        worst = max(worst, d)
        if d > SCORE_TOL:
            diffs.append({"field": f"{name}[{i}].score", "first": ra["score"], "rerun": rb["score"], "abs_diff": d})
    stats[name] = {"rows": len(a), "max_abs_score_diff": worst,
                   "threshold_crossings": sum((ra["score"] > 0.5) != (rb["score"] > 0.5) for ra, rb in zip(a, b))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", default="results/test")
    ap.add_argument("--first-summary", default="results/test-amendment-1")
    ap.add_argument("--rerun", default="results/rerun/test")
    ap.add_argument("--rerun-summary", default="results/rerun/test-amendment-1")
    ap.add_argument("--rerun-private", default="private/rerun")
    ap.add_argument("--receipt", default="results/rerun-receipt.json.gz")
    ap.add_argument("--venv", default=None,
                    help="rerun environment; by default the one whose interpreter the rerun's progress.jsonl records")
    ap.add_argument("--launcher", default="scripts/rerun_launch.sh")
    ap.add_argument("--launch-log", default="results/logs/rerun-launch.log")
    ap.add_argument("--prior-log", action="append", default=[], help="launch log of an earlier attempt that did not finish")
    ap.add_argument("--out", default="results/rerun.json")
    a = ap.parse_args(argv)
    out = os.path.join(ROOT, a.out)
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {out}")
    j = lambda *p: os.path.join(ROOT, *p)  # noqa: E731
    diffs, stats, compared = [], {}, []
    for n in ["base-scores.jsonl"] + [f"seeded-scores-s{s}.jsonl" for s in SEEDS]:
        compare_scores(n, read_jsonl(j(a.first, n)), read_jsonl(j(a.rerun, n)), diffs, stats)
        compared.append(f"{a.rerun}/{n}: {', '.join(IDENTITY)} exact; score within {SCORE_TOL}")
    with open(j(a.first_summary, "summary.json")) as f:
        s1 = json.load(f)
    with open(j(a.rerun_summary, "summary.json")) as f:
        s2 = json.load(f)
    f1, f2 = flatten(s1), flatten(s2)
    worst_gap = 0.0
    for k in sorted(set(f1) | set(f2)):
        v1, v2 = f1.get(k), f2.get(k)
        if isinstance(v1, bool) or isinstance(v2, bool) or not isinstance(v1, (int, float)) or not isinstance(v2, (int, float)):
            if v1 != v2:
                diffs.append({"field": f"summary.{k}", "first": v1, "rerun": v2})
            continue
        if isinstance(v1, int) and isinstance(v2, int):
            if v1 != v2:
                diffs.append({"field": f"summary.{k}", "first": v1, "rerun": v2})
            continue
        d = abs(v1 - v2)
        if k.endswith("primary_gap"):
            worst_gap = max(worst_gap, d)
        if d > GAP_TOL * max(1.0, abs(v1)):  # fractions: 0.5 points; counts such as estimated misses: 0.5% relative
            diffs.append({"field": f"summary.{k}", "first": v1, "rerun": v2, "abs_diff": d})
    compared.append(f"{a.rerun_summary}/summary.json: every field ({len(f1)}); integer counts exact, fractions within {GAP_TOL} absolute (primary gap rule of PROTOCOL.md), values above 1 within {GAP_TOL} relative")
    with open(j(a.first_summary, "reproduction.json")) as f:
        r1 = json.load(f)
    with open(j(a.rerun_summary, "reproduction.json")) as f:
        r2 = json.load(f)
    for d in r1:
        for k in ("ours", "within"):
            ok = r1[d][k] == r2.get(d, {}).get(k) if k == "within" else abs(r1[d][k] - r2.get(d, {}).get(k, 1e9)) <= 100 * GAP_TOL
            if not ok:
                diffs.append({"field": f"reproduction.{d}.{k}", "first": r1[d][k], "rerun": r2.get(d, {}).get(k)})
    compared.append(f"{a.rerun_summary}/reproduction.json: BAcc within 0.5 points, within-tolerance flags exact")
    audit_same = None
    pa, pb = j("private/audit-sheet.jsonl"), j(a.rerun_private, "audit-sheet.jsonl")
    if os.path.exists(pa) and os.path.exists(pb):
        audit_same = [r["uid"] for r in read_jsonl(pa)] == [r["uid"] for r in read_jsonl(pb)]
        if not audit_same:
            diffs.append({"field": "private audit-sheet uid draw", "first": "first draw", "rerun": "different draw"})
        compared.append("private audit sheet: uid draw exact (only the boolean is recorded here)")
    seeded_text_same = {}
    for s in SEEDS:
        qa, qb = j(f"private/test-seeded-s{s}.jsonl"), j(a.rerun_private, f"test-seeded-s{s}.jsonl")
        if os.path.exists(qa) and os.path.exists(qb):
            seeded_text_same[s] = sha256(qa) == sha256(qb)
            if not seeded_text_same[s]:
                diffs.append({"field": f"private seeded claims s{s}", "first": sha256(qa), "rerun": sha256(qb)})
    compared.append("private seeded claim texts per seed: sha256 exact (only the boolean is recorded here)")
    receipt = j(a.receipt)
    rc = None
    if os.path.exists(receipt):
        with gzip.open(receipt) as f:
            rec = json.load(f)
        rc = {"returncode": rec.get("returncode"), "seconds": rec.get("seconds"), "timed_out": rec.get("timed_out"), "cmd": rec.get("cmd")}
        if rec.get("returncode") != 0:
            diffs.append({"field": "rerun exit code", "first": "scores complete (sealed run exit 1 after scoring, amendment exit 0)", "rerun": rec.get("returncode")})
    with open(j(a.rerun, "progress.jsonl")) as f:
        env = json.loads(f.readline())
    first_rows = read_jsonl(j(a.first, "base-scores.jsonl")) + [r for s in SEEDS for r in read_jsonl(j(a.first, f"seeded-scores-s{s}.jsonl"))]
    nearest = min(abs(r["score"] - 0.5) for r in first_rows)
    interpreter = env.get("python")
    venv = a.venv
    if venv is None:
        venv = os.path.relpath(os.path.dirname(os.path.dirname(interpreter)), ROOT) if interpreter else "(interpreter not recorded)"
    first_env = os.path.join(ROOT, "environment/.venv") + os.sep
    prior = []
    for p in a.prior_log:
        with open(j(p)) as f:
            lines = f.read().splitlines()
        prior.append({"log": p, "sha256": sha256(j(p)), "first_line": lines[0] if lines else "",
                      "exit_lines": [ln for ln in lines if " exit " in ln], "finished": any(ln.startswith("compare exit") for ln in lines)})
    record = {
        "label": "clean rerun",
        "attempt": len(prior) + 1,
        "prior_attempts": prior,
        "environment": f"fresh venv {venv} built by uv sync --frozen --no-cache from environment/uv.lock; "
                       "PYTHONDONTWRITEBYTECODE=1 and python -B, HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1, HF_HOME/TORCH_HOME/XDG_CACHE_HOME set to an empty "
                       "package directory; model weights and public data read from their pinned files",
        "environment_recorded": env,
        "rerun_interpreter_outside_first_run_env": (not interpreter.startswith(first_env)) if interpreter else None,
        "commands": [f"{a.launcher} (see {a.launch_log})", rc["cmd"] if rc else None],
        "receipt": rc,
        "compared": compared,
        "excluded_fields": ["timings and batch_seconds in progress.jsonl", "receipt stdout and stderr"],
        "tolerances": {"base and seeded scores": SCORE_TOL, "primary gap (fraction)": GAP_TOL, "other summary values (fraction)": GAP_TOL,
                       "identities and counts": "exact"},
        "score_stats": stats,
        "primary_gap_abs_diff_max": worst_gap,
        "first_run_min_distance_to_threshold": nearest,
        "audit_sheet_identical": audit_same,
        "seeded_claim_texts_identical": seeded_text_same,
        "matched": not diffs,
        "differences": diffs[:200],
        "n_differences": len(diffs),
        "comparator": "validate/compare_rerun.py",
        "driver_sha256": {p: sha256(j(p)) for p in ("scripts/rerun_clean.py", a.launcher, "validate/compare_rerun.py")},
    }
    with open(out, "x") as f:
        json.dump(record, f, indent=1)
    print(json.dumps({"matched": record["matched"], "n_differences": len(diffs), "score_stats": stats, "primary_gap_abs_diff_max": worst_gap}, indent=1))


if __name__ == "__main__":
    main()
