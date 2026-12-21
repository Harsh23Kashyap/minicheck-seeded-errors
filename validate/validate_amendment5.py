"""Second implementation for AMENDMENT-5 (results/test-amendment-5-analysis/analysis.json).

AMENDMENT-5 runs the AMENDMENT-4 design unchanged into a new folder, so every count, gap, interval and
verdict is recomputed by validate/validate_amendment4.py (a validator, not producer code; it imports nothing
from src/ or scripts/), pointed at results/test-amendment-5 and with the sixth seal added. This file adds
the checks AMENDMENT-5.md introduces:
- same-checkpoint comparison with the kept AMENDMENT-4 partial files, recomputed by uid (base 2,020 rows,
  edit seeds 0 and 1 by edit uid; tolerance 1e-4, decision flips at 0.5) and compared with
  a4-base-check.json and a4-seed-check-s0/s1.json;
- the AMENDMENT-4 partial files still carry the sha256 recorded in HANDOFF.md (never written by AMENDMENT-5);
- one receipt per stage (base, seed0 to seed4, analyse), each exit 0 and not timed out;
- results/extension-run.json lists outputs that exist.
Planted corruptions: the 7 of validate_amendment4.py plus 2 for the same-checkpoint check (a seed-1 score
moved by 0.001, a base row dropped); each must be rejected.

Usage: validate_amendment5.py [--in results/test-amendment-5] [--a4 results/test-amendment-5-analysis]
                              [--out results/amendment-5-validation.json]
"""
import argparse
import copy
import glob
import gzip
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import validate_amendment4 as va4  # noqa: E402  (second implementation, not producer code)

ROOT = va4.ROOT
va4.SEALS = va4.SEALS + ("results/freeze-amendment-5.json",)
A4_DIR = "results/test-amendment-4"
A4_HASH = {"cohort.jsonl": "be4c9e64fe2141d315f664ae69bab9502222518ccd21748203ce5b54a222402c",
           "base-scores.jsonl": "71536c036026a92566dbf96a2160e1ba66a85296a346b620c34f2e8476d97f4f",
           "seeded-scores-s0.jsonl": "d01db0b1a9039179365eafe432549096dcbc295945b6fd3bd649b7c15769222e",
           "seeded-scores-s1.jsonl": "9fce5777311ad2ef28c31dda4dbfd915a5441f5b3a947286422ce7aed98afba5",
           "sota-rescore-check.json": "00f40b5a6e8e6d94711222782b069401cba5212ce3949902491546336e0f59cb"}
STAGES = ("base", "seed0", "seed1", "seed2", "seed3", "seed4", "analyse")
TOL = 1e-4


def same_checkpoint(new_rows, old_rows):
    n, o = {r["uid"]: r["score"] for r in new_rows}, {r["uid"]: r["score"] for r in old_rows}
    both = sorted(set(n) & set(o))
    d = [abs(n[u] - o[u]) for u in both]
    return {"n_new": len(n), "n_old": len(o), "n_compared": len(both), "only_new": len(set(n) - set(o)),
            "only_old": len(set(o) - set(n)), "max_abs_diff": max(d) if d else None,
            "n_above_tolerance": sum(x > TOL for x in d), "tolerance": TOL,
            "decision_flips": sum((n[u] > va4.T) != (o[u] > va4.T) for u in both)}


def extra(raw, inp, chk):
    rec = {}
    old = {p: open(os.path.join(ROOT, A4_DIR, p)).read() for p in A4_HASH}
    for p, h in A4_HASH.items():
        chk(f"AMENDMENT-4 partial {p} sha256 unchanged", va4.sha(old[p]) == h, "", kind="hash")
    pairs = {"a4-base-check.json": ("base-scores.jsonl", "base-scores.jsonl"),
             "a4-seed-check-s0.json": ("seeded-scores-s0.jsonl", "seeded-scores-s0.jsonl"),
             "a4-seed-check-s1.json": ("seeded-scores-s1.jsonl", "seeded-scores-s1.jsonl")}
    for check_file, (new_p, old_p) in pairs.items():
        got = same_checkpoint(va4.jl(raw[new_p]), va4.jl(old[old_p]))
        rep = json.load(open(os.path.join(ROOT, inp, check_file)))
        for k, v in got.items():
            if k == "max_abs_diff":
                chk.close(f"{check_file} {k}", v, rep.get(k))
            else:
                chk(f"{check_file} {k}", rep.get(k) == v, f"got {v} reported {rep.get(k)}")
        chk(f"{check_file} within tolerance, no flips", got["n_above_tolerance"] == 0 and got["decision_flips"] == 0
            and got["only_new"] == 0 and got["only_old"] == 0, got)
        rec[check_file] = got
    rec["byte_identical_to_amendment4"] = {p: va4.sha(raw[p]) == A4_HASH[p] for p in A4_HASH if p in raw}
    rdir = os.path.join(ROOT, f"{inp}-receipts")
    for st in STAGES:
        fs = sorted(glob.glob(os.path.join(rdir, f"{st}-attempt*.json.gz")))
        ok = bool(fs)
        if fs:
            r = json.load(gzip.open(fs[-1]))
            ok = r.get("returncode") == 0 and r.get("timed_out") is False
        chk(f"receipt {st} exit 0", ok, [os.path.basename(f) for f in fs], kind="run")
        rec.setdefault("receipts", {})[st] = [os.path.relpath(f, ROOT) for f in fs]
    run = json.load(open(os.path.join(ROOT, "results/extension-run.json")))
    chk("extension-run.json ran and exit 0", run.get("ran") is True and run.get("exit_code") == 0, "", kind="run")
    missing = [o for o in run.get("outputs", []) if not os.path.exists(os.path.join(ROOT, o))]
    chk("extension-run.json outputs exist", run.get("outputs") and not missing, missing, kind="run")
    return rec


def primary(rec):
    out = {}
    for d in va4.DS:
        s0 = rec["seeds"]["0"][d]
        out[d] = {name: {f: s0[name].get(f) for f in
                         ("overlap_documents", "natural_errors", "seeded_edits", "natural_recall", "seeded_recall",
                          "gap_doc_weighted", "gap_doc_weighted_ci95", "gap_doc_weighted_ci95_own_stream",
                          "verdict", "verdict_own_stream")}
                  for name in ("all_groups|accepted", "not_in_sota_file|accepted", "all_groups|accepted_entity_excluded")}
        out[d]["reference_sota_dataset_level_gap"] = rec["reference_gaps"]["0"][d]
        out[d]["seed_stability_all_groups"] = rec["seed_stability"][f"{d}|all_groups|accepted"]
    return out


def corruptions(raw, report, prog, inp, a4, cohort_ref):
    tests = va4.corruptions(raw, report, prog, inp, a4, cohort_ref)

    def run(name, mutate):
        r2 = dict(raw)
        mutate(r2)
        chk = va4.Check()
        try:
            va4.recompute(r2, copy.deepcopy(report), prog, chk, inp, a4, cohort_ref, intervals=False)
            extra(r2, inp, chk)
        except Exception as e:  # a crash on corrupt input counts as rejection
            chk("crash", False, repr(e))
        fails = chk.failed
        tests.append({"name": name, "rejected": bool(fails), "failed_checks": len(fails),
                      "failed_content_checks": sum(f["kind"] == "content" for f in fails),
                      "first_failures": [f["name"] for f in fails[:4]]})

    def nudge(r2):
        ls = r2["seeded-scores-s1.jsonl"].splitlines()
        o = json.loads(ls[0])
        o["score"] = min(1.0, o["score"] + 0.001) if o["score"] < 0.999 else o["score"] - 0.001
        r2["seeded-scores-s1.jsonl"] = "\n".join([json.dumps(o)] + ls[1:]) + "\n"

    def drop(r2):
        ls = r2["base-scores.jsonl"].splitlines()
        r2["base-scores.jsonl"] = "\n".join(ls[1:]) + "\n"

    run("same-checkpoint: one seed-1 score moved by 0.001", nudge)
    run("membership change: first base row dropped", drop)
    return tests


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="results/test-amendment-5")
    ap.add_argument("--a4", default="results/test-amendment-5-analysis")
    ap.add_argument("--out", default="results/amendment-5-validation.json")
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    out = a.out if os.path.isabs(a.out) else os.path.join(ROOT, a.out)
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {a.out}")
    raw, report, prog = va4.load(a.inp, a.a4)
    cohort_ref = va4.rebuild_cohort()
    chk = va4.Check()
    rec = va4.recompute(raw, report, prog, chk, a.inp, a.a4, cohort_ref)
    rec["amendment5"] = extra(raw, a.inp, chk)
    rec["primary_seed0"] = primary(rec)
    tests = corruptions(raw, report, prog, a.inp, a.a4, cohort_ref)
    passed = not chk.failed and all(t["rejected"] for t in tests)
    inputs = {(p if p.startswith("results/") else f"{a.inp}/{p}"): va4.sha(v) for p, v in raw.items()}
    inputs[f"{a.a4}/analysis.json"] = va4.file_sha(os.path.join(ROOT, a.a4, "analysis.json"))
    inputs["cache aggre_fact_final.csv"] = va4.file_sha(va4.FULL_CSV)
    inputs["cache aggre_fact_sota.csv"] = va4.file_sha(va4.SOTA_CSV)
    record = {"validator": "validate/validate_amendment5.py", "validator_sha256": va4.file_sha(__file__),
              "uses": {"validate/validate_amendment4.py": va4.file_sha(va4.__file__)},
              "checked": f"{a.a4}/analysis.json", "scores_from": a.inp,
              "written_from": ["AMENDMENT-5.md", "AMENDMENT-4.md", "AMENDMENT-3.md", "PROTOCOL.md",
                               "pinned AggreFact csv files", "raw score files"],
              "imports_producer": False, "inputs": inputs, "passed": passed,
              "n_checks": len(chk.items), "n_failed": len(chk.failed),
              "tolerances": {"counts, points, verdicts": va4.EXACT, "intervals, named stream": va4.EXACT,
                             "intervals, own stream PCG64 31337+seed": va4.CI_TOL, "rescoring check": va4.RESCORE_TOL,
                             "same-checkpoint check": TOL},
              "failed": chk.failed, "checks": chk.items, "corruption_tests": tests, "recomputed": rec}
    with open(out, "x") as f:
        json.dump(record, f, indent=1)
    print(f"passed={passed} checks={len(chk.items)} failed={len(chk.failed)} "
          f"corruptions rejected={sum(t['rejected'] for t in tests)}/{len(tests)}")
    for c in chk.failed[:20]:
        print("FAIL", c["name"], c["detail"])
    print(json.dumps(rec["primary_seed0"], indent=1))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
