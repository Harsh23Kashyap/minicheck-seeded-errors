"""Compare the clean rerun of the AMENDMENT-5 analysis with the first run; writes results/rerun-amendment-5.json.

Same rules as compare_rerun_amendment4.py (its diff function is reused): every count, verdict and string
identical, every number within 1e-12; progress.jsonl compared on input hashes and stage order, its
"seconds" fields excluded as timings.

Usage: compare_rerun_amendment5.py --rerun results/rerun-7/test-amendment-5-analysis --receipt <gz>
       --venv <dir> --launcher <sh> --launch-log <log>
"""
import argparse
import gzip
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_rerun_amendment4 import ROOT, TOL, diff, sha  # noqa: E402  (validator code, not producer code)

FIRST = "results/test-amendment-5-analysis"
SCORES = "results/test-amendment-5"


def main():
    ap = argparse.ArgumentParser()
    for k in ("--rerun", "--receipt", "--venv", "--launcher", "--launch-log"):
        ap.add_argument(k, required=True)
    ap.add_argument("--out", default="results/rerun-amendment-5.json")
    a = ap.parse_args()
    os.chdir(ROOT)
    if os.path.exists(a.out):
        sys.exit(f"refusing to overwrite {a.out}")
    first, rerun = (json.load(open(f"{d}/analysis.json")) for d in (FIRST, a.rerun))
    differences, counter = [], {"exact": 0, "numeric": 0, "max_abs_diff": 0.0}
    diff(first, rerun, "analysis.json", differences, counter)
    p1, p2 = ([json.loads(x) for x in open(f"{d}/progress.jsonl")] for d in (FIRST, a.rerun))
    if p1[0].get("sha256") != p2[0].get("sha256"):
        differences.append({"path": "progress.jsonl/0/sha256", "first": p1[0].get("sha256"), "rerun": p2[0].get("sha256")})
    if [x.get("stage") for x in p1] != [x.get("stage") for x in p2]:
        differences.append({"path": "progress.jsonl stages", "first": [x.get("stage") for x in p1],
                            "rerun": [x.get("stage") for x in p2]})
    receipt = json.load(gzip.open(a.receipt))
    checks = {f: json.load(open(f"{SCORES}/{f}")) for f in ("a4-base-check.json", "a4-seed-check-s0.json", "a4-seed-check-s1.json")}
    rec = {
        "label": "clean rerun of the AMENDMENT-5 analysis",
        "environment": f"fresh venv {os.path.relpath(a.venv, ROOT)} built by uv sync --frozen --no-cache from environment/uv.lock; "
                       "PYTHONDONTWRITEBYTECODE=1 and python -B (no bytecode cache), HF_HOME, TORCH_HOME and XDG_CACHE_HOME "
                       "pointed at an empty directory, Hugging Face offline; output into a new directory",
        "rerun_interpreter_outside_first_run_env": os.path.realpath(a.venv) != os.path.realpath(os.path.join(ROOT, "environment/.venv")),
        "rerun_venv": os.path.relpath(a.venv, ROOT), "first_run_venv": "environment/.venv",
        "commands": [f"bash {a.launcher}",
                     f"{os.path.relpath(a.venv, ROOT)}/bin/python -B scripts/analyse_amendment4.py --in {SCORES} --out {a.rerun}"],
        "scope": "Analysis step of AMENDMENT-5 only (scripts/analyse_amendment4.py on results/test-amendment-5): within-document "
                 "gaps per dataset, edit seed and stratum, the entity-excluded arm, verdicts and seed stability. The model scoring "
                 "was not re-run by this stage. Its repeats: the 2,020 base rows and the edits of seeds 0 and 1 were scored twice "
                 "by separate processes (AMENDMENT-4 on 11 Dec, AMENDMENT-5 on 12 Dec) and the files are byte-identical "
                 "(a4-*-check.json, max difference 0.0, 0 flips); seeds 2 to 4 were scored once; the 344-row SOTA-file subset "
                 "matches the sealed SOTA run within 2.9e-6. A full scoring rerun is unrun.",
        "scoring_repeat_checks": checks,
        "receipt": a.receipt, "receipt_exit_code": receipt.get("exit_code", receipt.get("returncode")),
        "compared": [f"{FIRST}/analysis.json (every field)", f"{FIRST}/progress.jsonl (input hashes and stage order)"],
        "excluded_fields": ["progress.jsonl seconds (timings)", "receipt stdout, stderr and timings"],
        "tolerances": {"counts, verdicts, strings and booleans": "exact", "numbers": TOL},
        "n_exact_fields": counter["exact"], "n_numeric_fields": counter["numeric"],
        "max_abs_numeric_diff": counter["max_abs_diff"],
        "first_run": FIRST, "first_run_sha256": sha(f"{FIRST}/analysis.json"), "rerun_sha256": sha(f"{a.rerun}/analysis.json"),
        "byte_identical": sha(f"{FIRST}/analysis.json") == sha(f"{a.rerun}/analysis.json"),
        "matched": not differences, "differences": differences[:50], "n_differences": len(differences),
        "comparator": "validate/compare_rerun_amendment5.py",
        "driver_sha256": {p: sha(p) for p in (a.launcher, "validate/compare_rerun_amendment5.py",
                                              "validate/compare_rerun_amendment4.py", "scripts/analyse_amendment4.py")},
        "launch_log": a.launch_log,
    }
    with open(a.out, "x") as f:
        json.dump(rec, f, indent=1)
    print(f"matched={rec['matched']} differences={len(differences)} numeric={counter['numeric']} max_abs={counter['max_abs_diff']}")
    return 0 if rec["matched"] else 1


if __name__ == "__main__":
    sys.exit(main())
