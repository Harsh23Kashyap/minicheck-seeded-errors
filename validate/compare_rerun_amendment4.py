"""Compare the clean rerun of the AMENDMENT-4 analysis with the first run; writes results/rerun-amendment-4.json.

Rules (PROTOCOL.md Rerun tolerance, applied to an analysis-only step): every count, verdict and string
must be identical; every number within 1e-12 absolute (the analysis is deterministic numpy on the same
score files, so any difference is reported, not explained away). progress.jsonl is compared on its
input hashes only; its "seconds" fields are timings and excluded.

Usage: compare_rerun_amendment4.py --rerun results/rerun-6/test-amendment-4-analysis --receipt <gz> --venv <dir>
       --launcher <sh> --launch-log <log>
"""
import argparse
import gzip
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIRST = "results/test-amendment-4-analysis"
TOL = 1e-12


def sha(p):
    with open(os.path.join(ROOT, p), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def diff(a, b, path, out, counter):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append({"path": f"{path}/{k}", "first": a.get(k, "<missing>"), "rerun": b.get(k, "<missing>")})
            else:
                diff(a[k], b[k], f"{path}/{k}", out, counter)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append({"path": path, "first": f"len {len(a)}", "rerun": f"len {len(b)}"})
        for i, (x, y) in enumerate(zip(a, b)):
            diff(x, y, f"{path}/{i}", out, counter)
    elif isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        counter["exact"] += 1
        if a != b:
            out.append({"path": path, "first": a, "rerun": b})
    else:
        counter["numeric"] += 1
        d = abs(a - b)
        counter["max_abs_diff"] = max(counter["max_abs_diff"], d)
        if d > TOL:
            out.append({"path": path, "first": a, "rerun": b, "abs_diff": d})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rerun", required=True)
    ap.add_argument("--receipt", required=True)
    ap.add_argument("--venv", required=True)
    ap.add_argument("--launcher", required=True)
    ap.add_argument("--launch-log", required=True)
    ap.add_argument("--out", default="results/rerun-amendment-4.json")
    ap.add_argument("--first", default=FIRST)
    a = ap.parse_args()
    os.chdir(ROOT)
    if os.path.exists(a.out):
        sys.exit(f"refusing to overwrite {a.out}")
    FIRST_ = a.first
    first = json.load(open(f"{FIRST_}/analysis.json"))
    rerun = json.load(open(f"{a.rerun}/analysis.json"))
    differences, counter = [], {"exact": 0, "numeric": 0, "max_abs_diff": 0.0}
    diff(first, rerun, "analysis.json", differences, counter)
    prog = lambda d: [json.loads(x) for x in open(f"{d}/progress.jsonl")]
    p1, p2 = prog(FIRST_), prog(a.rerun)
    if p1[0].get("sha256") != p2[0].get("sha256"):
        differences.append({"path": "progress.jsonl/0/sha256", "first": p1[0].get("sha256"), "rerun": p2[0].get("sha256")})
    if [x.get("stage") for x in p1] != [x.get("stage") for x in p2]:
        differences.append({"path": "progress.jsonl stages", "first": [x.get("stage") for x in p1], "rerun": [x.get("stage") for x in p2]})
    receipt = json.load(gzip.open(a.receipt))
    py = os.path.join(a.venv, "bin", "python")
    rec = {
        "label": "clean rerun of AMENDMENT-4",
        "environment": f"fresh venv {os.path.relpath(a.venv, ROOT)} built by uv sync --frozen --no-cache from environment/uv.lock; "
                       "PYTHONDONTWRITEBYTECODE=1 and python -B (no bytecode cache), HF_HOME, TORCH_HOME and XDG_CACHE_HOME "
                       "pointed at an empty directory, Hugging Face offline; output into a new directory",
        # both venvs link to the same uv-managed CPython binary, so compare the venv directories, not the binary
        "rerun_interpreter_outside_first_run_env": os.path.realpath(a.venv) != os.path.realpath(os.path.join(ROOT, "environment/.venv")),
        "rerun_venv": os.path.relpath(a.venv, ROOT), "first_run_venv": "environment/.venv",
        "commands": [f"bash {a.launcher}",
                     f"{os.path.relpath(a.venv, ROOT)}/bin/python -B scripts/analyse_amendment4.py --out {a.rerun}"],
        "scope": "Analysis step of AMENDMENT-4 only: the within-document gaps per dataset, edit seed and stratum (all system "
                 "groups, rows not in the SOTA file, rows in the SOTA file), the entity-excluded arm, verdicts and seed stability, "
                 "re-run from the kept AMENDMENT-4 score files. The model scoring step was not re-run; its only repeat is the "
                 "344-row rescoring check against the sealed SOTA run (results/test-amendment-4/sota-rescore-check.json), "
                 "which is a same-checkpoint check on a subset, not a full rerun.",
        "receipt": a.receipt, "receipt_exit_code": receipt.get("exit_code", receipt.get("returncode")),
        "compared": ["results/test-amendment-4-analysis/analysis.json (every field)", "results/test-amendment-4-analysis/progress.jsonl (input hashes and stage order)"],
        "excluded_fields": ["progress.jsonl seconds (timings)", "receipt stdout, stderr and timings"],
        "tolerances": {"counts, verdicts, strings and booleans": "exact", "numbers": TOL},
        "n_exact_fields": counter["exact"], "n_numeric_fields": counter["numeric"],
        "max_abs_numeric_diff": counter["max_abs_diff"],
        "first_run": FIRST_, "first_run_sha256": sha(f"{FIRST_}/analysis.json"), "rerun_sha256": sha(f"{a.rerun}/analysis.json"),
        "byte_identical": sha(f"{FIRST_}/analysis.json") == sha(f"{a.rerun}/analysis.json"),
        "matched": not differences, "differences": differences[:50], "n_differences": len(differences),
        "comparator": "validate/compare_rerun_amendment4.py",
        "driver_sha256": {p: sha(p) for p in (a.launcher, "validate/compare_rerun_amendment4.py", "scripts/analyse_amendment4.py")},
        "launch_log": a.launch_log,
    }
    with open(a.out, "w") as f:
        json.dump(rec, f, indent=1)
    print(f"matched={rec['matched']} differences={len(differences)} numeric={counter['numeric']} max_abs={counter['max_abs_diff']}")
    return 0 if rec["matched"] else 1


if __name__ == "__main__":
    sys.exit(main())
