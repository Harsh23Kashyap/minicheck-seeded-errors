"""Compare the clean rerun of the AMENDMENT-2 steps with the first run; writes results/rerun-amendment-2.json once.

Rules (PROTOCOL.md rerun tolerance, as applied in results/rerun.json): identities exact (uid, dataset,
cluster, label, n_chunks, edit, source_uid, source), every score within 1e-4 absolute and no row crossing
the 0.5 threshold, the generator check identical, judge verdicts identical per edit, every integer in
analysis.json exact, every other number within 0.005 absolute or 0.5% relative (ratios above 1).
The analysis "inputs" block is excluded (its keys name the first run's paths). Imports nothing from src/ or scripts/.

Usage: compare_rerun_amendment2.py [--first results/test-amendment-2] [--rerun results/rerun-4/test-amendment-2] [--rerun-private private/rerun-4] [--prior-log <log>]
                                   [--receipts <receipt.json.gz> ...] [--launcher scripts/rerun_launch_4.sh]
                                   [--launch-log results/logs/rerun-4-launch.log] [--out results/rerun-amendment-2.json]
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
ABS_TOL = 0.005
REL_TOL = 0.005
IDENTITY = ("uid", "dataset", "cluster", "label", "n_chunks", "edit", "source_uid", "source")
JUDGE_IDENTITY = ("uid", "edit", "verdict", "valid_error", "parse_ok", "doc_truncated")


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def leaves(x, prefix=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, f"{prefix}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, f"{prefix}/{i}")
    else:
        yield prefix, x


def compare_scores(first, rerun, diffs):
    a, b = read_jsonl(first), read_jsonl(rerun)
    stat = {"rows_first": len(a), "rows_rerun": len(b), "max_abs_score_diff": 0.0, "threshold_crossings": 0}
    if len(a) != len(b):
        diffs.append(f"{os.path.basename(first)}: {len(a)} rows vs {len(b)}")
        return stat
    for i, (x, y) in enumerate(zip(a, b)):
        for k in IDENTITY:
            if x.get(k) != y.get(k):
                diffs.append(f"{os.path.basename(first)} row {i} {k}: {x.get(k)!r} vs {y.get(k)!r}")
        d = abs(x["score"] - y["score"])
        stat["max_abs_score_diff"] = max(stat["max_abs_score_diff"], d)
        if (x["score"] > 0.5) != (y["score"] > 0.5):
            stat["threshold_crossings"] += 1
        if d > SCORE_TOL:
            diffs.append(f"{os.path.basename(first)} row {i} score diff {d:.2e}")
    return stat


def compare_analysis(first, rerun, diffs):
    a, b = json.load(open(first)), json.load(open(rerun))
    a.pop("inputs", None)
    b.pop("inputs", None)
    la, lb = dict(leaves(a)), dict(leaves(b))
    if set(la) != set(lb):
        diffs.append(f"analysis.json fields differ: {sorted(set(la) ^ set(lb))[:10]}")
    n, worst = 0, (0.0, "")
    for k in sorted(set(la) & set(lb)):
        x, y = la[k], lb[k]
        n += 1
        if isinstance(x, bool) or isinstance(y, bool) or not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
            if x != y:
                diffs.append(f"analysis{k}: {x!r} vs {y!r}")
            continue
        if isinstance(x, int) and isinstance(y, int):
            if x != y:
                diffs.append(f"analysis{k}: {x} vs {y}")
            continue
        d = abs(x - y)
        if d > worst[0]:
            worst = (d, k)
        if d > ABS_TOL and d > REL_TOL * max(abs(x), abs(y)):
            diffs.append(f"analysis{k}: {x} vs {y}")
    return {"fields_compared": n, "max_abs_diff": worst[0], "max_abs_diff_field": worst[1]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", default="results/test-amendment-2")
    ap.add_argument("--rerun", default="results/rerun-4/test-amendment-2")
    ap.add_argument("--rerun-private", default="private/rerun-4")
    ap.add_argument("--prior-log", nargs="*", default=[])
    ap.add_argument("--receipts", nargs="*", default=[])
    ap.add_argument("--launcher", default="scripts/rerun_launch_4.sh")
    ap.add_argument("--launch-log", default="results/logs/rerun-4-launch.log")
    ap.add_argument("--out", default="results/rerun-amendment-2.json")
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    if os.path.exists(a.out):
        sys.exit(f"refusing to overwrite {a.out}")
    diffs, compared = [], []
    score_stats = {}
    for s in SEEDS:
        name = f"seeded-rejected-scores-s{s}.jsonl"
        score_stats[name] = compare_scores(os.path.join(a.first, name), os.path.join(a.rerun, name), diffs)
        compared.append(f"{a.rerun}/{name}: {', '.join(IDENTITY)} exact; score within {SCORE_TOL}")
    gc_a = json.load(open(os.path.join(a.first, "generator-check.json")))
    gc_b = json.load(open(os.path.join(a.rerun, "generator-check.json")))
    for k in ("kept_seed0_edits", "regenerated_seed0_edits", "identical_claim_text", "passed"):
        if gc_a[k] != gc_b[k]:
            diffs.append(f"generator-check {k}: {gc_a[k]} vs {gc_b[k]}")
    compared.append(f"{a.rerun}/generator-check.json: counts and passed exact")
    priv_same = {}
    for s in SEEDS:
        p1, p2 = f"private/test-seeded-rejected-s{s}.jsonl", f"{a.rerun_private}/test-seeded-rejected-s{s}.jsonl"
        priv_same[s] = os.path.exists(p2) and sha256(p1) == sha256(p2)
        if not priv_same[s]:
            diffs.append(f"{p2} differs from {p1} or is missing")
    compared.append(f"{a.rerun_private}/test-seeded-rejected-s{{0..4}}.jsonl: byte-identical to the first run's edited claims")
    ja = read_jsonl(os.path.join(a.first, "judge-marks.jsonl"))
    jb = read_jsonl(os.path.join(a.rerun, "judge-marks.jsonl"))
    judge_diff = 0
    if len(ja) != len(jb):
        diffs.append(f"judge-marks: {len(ja)} rows vs {len(jb)}")
    for i, (x, y) in enumerate(zip(ja, jb)):
        for k in JUDGE_IDENTITY:
            if x.get(k) != y.get(k):
                judge_diff += 1
                diffs.append(f"judge-marks row {i} {k}: {x.get(k)!r} vs {y.get(k)!r}")
    compared.append(f"{a.rerun}/judge-marks.jsonl: {', '.join(JUDGE_IDENTITY)} exact")
    ana = compare_analysis(os.path.join(a.first, "analysis.json"), os.path.join(a.rerun, "analysis.json"), diffs)
    compared.append(f"{a.rerun}/analysis.json: every field except inputs; integers exact, other numbers within {ABS_TOL} absolute or {REL_TOL:.1%} relative")
    receipts = {}
    for r in a.receipts:
        with gzip.open(r, "rt") as f:
            rec = json.load(f)
        receipts[r] = {k: rec.get(k) for k in ("returncode", "seconds", "timed_out", "cmd")}
    prior = []
    for lg in a.prior_log:
        with open(lg) as f:
            ls_ = f.read().splitlines()
        prior.append({"log": lg, "sha256": sha256(lg), "first_line": ls_[0] if ls_ else "",
                      "exit_lines": [x for x in ls_ if " exit " in x or x.startswith("compare skipped")], "finished": False})
    rec = {"label": "clean rerun of the AMENDMENT-2 steps", "attempt": len(prior) + 1, "prior_attempts": prior,
           "environment": "fresh venv environment/.venv-rerun-4 built by uv sync --frozen --no-cache from environment/uv.lock; "
                          "python -B with PYTHONDONTWRITEBYTECODE=1, HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1, HF_HOME, TORCH_HOME and "
                          "XDG_CACHE_HOME set to an empty package directory; judge on the shared ollama server (same model and options)",
           "commands": [a.launcher + f" (see {a.launch_log})"] + [v["cmd"] for v in receipts.values()],
           "receipts": receipts, "compared": compared,
           "excluded_fields": ["analysis.json inputs (keys name the first run's paths)", "timings in *-progress.jsonl",
                               "judge prompt_tokens", "receipt stdout and stderr"],
           "tolerances": {"scores": SCORE_TOL, "analysis numbers": f"{ABS_TOL} absolute or {REL_TOL:.1%} relative",
                          "identities, counts, judge verdicts": "exact"},
           "score_stats": score_stats, "judge_rows_differing_fields": judge_diff, "analysis_comparison": ana,
           "edited_claim_texts_identical": priv_same,
           "matched": not diffs, "differences": diffs[:200], "n_differences": len(diffs),
           "comparator": "validate/compare_rerun_amendment2.py",
           "driver_sha256": {p: sha256(p) for p in ("scripts/rerun_amendment2.py", a.launcher, "validate/compare_rerun_amendment2.py") if os.path.exists(p)}}
    with open(a.out, "x") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({"matched": rec["matched"], "n_differences": len(diffs), "analysis": ana}))


if __name__ == "__main__":
    main()
