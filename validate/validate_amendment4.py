"""Second implementation of the AMENDMENT-4 analysis (results/test-amendment-4-analysis/analysis.json).

Written from AMENDMENT-4.md, AMENDMENT-3.md, PROTOCOL.md, the pinned AggreFact csv files and the raw
score files; imports nothing from src/ or scripts/. A claim is caught when its score is at or below 0.5
(PROTOCOL.md Primary endpoint). A document is sha1(document text)[:16].

Checks:
- the cohort rebuilt from data/aggre_fact_final.csv (test cut, origins cnndm and xsum, identical
  (document, summary) pairs kept once at the lowest csv row, pairs with conflicting labels dropped,
  documents holding both gold labels), its SOTA-file membership rebuilt from data/aggre_fact_sota.csv,
  and the label-only counts AMENDMENT-4.md states before the seal;
- base scores: same ids, documents and labels as the cohort; the 344-row rescoring check recomputed;
- edits per seed: label 0, one of the four sealed types, uid format, a supported source in the same
  document that scored above 0.5 (accepted-only), at most one edit per source and type;
- reference gaps (SOTA dataset-level accepted-only gap) recomputed from results/test/*.jsonl;
- per seed, dataset, stratum and arm: every count, recall, document-weighted and pooled gap, floor flag,
  edit-type count and verdict exact (1e-9); intervals twice, once with the resampling stream named in the
  analysis script's docstring (numpy default_rng([edit seed, dataset index, stratum index]), a trailing
  1 for the entity-excluded arm, integers(0, K, K) per resample over sorted document ids), which must
  match exactly, and once with this file's own stream (PCG64 31337 plus the edit seed), within CI_TOL;
- seed stability, input hashes, the five seals and the csv hash.
Planted corruptions (row reorder, score change, edit dropped, label flip, stratum flag change, document
id change, tampered reported value) must each be rejected.

Usage: validate_amendment4.py [--in results/test-amendment-4] [--a4 results/test-amendment-4-analysis]
                              [--out results/amendment-4-validation.json]
"""
import argparse
import copy
import csv
import hashlib
import json
import os
import random
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(os.path.dirname(os.path.dirname(ROOT)), "cache", "src", "Liyan06__AggreFact", "data")
FULL_CSV, SOTA_CSV = os.path.join(CACHE, "aggre_fact_final.csv"), os.path.join(CACHE, "aggre_fact_sota.csv")
FULL_SHA = "4dc307ee41129e9fd5dfb3b6b4dfb276b22e60b7bde1a3775941cecdb58dce45"
SEEDS = (0, 1, 2, 3, 4)
DS = ("AggreFact-CNN", "AggreFact-XSum")
ORIGIN = {"cnndm": "AggreFact-CNN", "xsum": "AggreFact-XSum"}
STRATA = ("all_groups", "not_in_sota_file", "in_sota_file")
TYPES = ("number", "date", "entity", "negation")
T = 0.5
N_BOOT = 10000
EXACT = 1e-9
CI_TOL = 0.03          # own-stream interval endpoints, absolute; 80 to 330 documents
RESCORE_TOL = 1e-4
FLOOR = {"documents": 20, "natural_errors": 30, "seeded_edits": 30}
BELOW = "below floor, descriptive only"
# label-only counts stated in AMENDMENT-4.md before the seal
STATED = {"AggreFact-CNN": {"test_rows": 3128, "documents": 330, "rows": 1792, "natural_errors": 589,
                            "supported_claims": 1203, "rows_in_sota_file": 307},
          "AggreFact-XSum": {"test_rows": 1660, "documents": 80, "rows": 228, "natural_errors": 133,
                             "supported_claims": 95, "rows_in_sota_file": 37}}
SEALS = ("results/freeze.json", "results/freeze-amendment-1.json", "results/freeze-amendment-2.json",
         "results/freeze-amendment-3.json", "results/freeze-amendment-4.json")


def caught(score):
    return score <= T


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def file_sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def doc_id(text):
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def pct(x):
    x = np.asarray(x, float)
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


class Check:
    def __init__(self):
        self.items = []

    def __call__(self, name, ok, detail="", kind="content"):
        self.items.append({"name": name, "ok": bool(ok), "kind": kind, "detail": str(detail)[:300]})

    def close(self, name, got, want, tol=EXACT):
        if got is None or want is None:
            return self(name, got is None and want is None, f"got {got} reported {want}")
        try:
            ok = abs(float(got) - float(want)) <= tol
        except (TypeError, ValueError):
            ok = False
        self(name, ok, f"got {got} reported {want}")

    def interval(self, name, got, want, tol):
        if got is None:
            return self(name, want in (None, [None, None]), f"got none reported {want}")
        try:
            ok = len(want) == 2 and all(abs(g - w) <= tol for g, w in zip(got, want))
        except TypeError:
            ok = False
        self(name, ok, f"second implementation [{got[0]:.4f}, {got[1]:.4f}] reported {want}")

    @property
    def failed(self):
        return [c for c in self.items if not c["ok"]]


def rebuild_cohort():
    """The AMENDMENT-4 cohort from the csv files, with no score."""
    rows = list(csv.DictReader(open(FULL_CSV, encoding="utf-8")))
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        if r["cut"] == "test" and r["origin"] in ORIGIN:
            groups[(r["origin"], r["doc"], r["summary"])].append(i)
    kept, conflicts, dups = [], 0, 0
    for (origin, doc, summ), idx in groups.items():
        labels = {rows[i]["label"] for i in idx}
        if len(labels) > 1:
            conflicts += 1
            continue
        dups += len(idx) - 1
        i = min(idx)
        kept.append({"uid": f"{ORIGIN[origin]}:full-test:{i}", "dataset": ORIGIN[origin], "cluster": doc_id(doc),
                     "label": int(rows[i]["label"]), "csv_row": i, "model_name": rows[i]["model_name"],
                     "source_benchmark": rows[i]["dataset"], "_key": (ORIGIN[origin], doc_id(doc), summ)})
    test_rows = {d: sum(r["dataset"] == d for r in kept) for d in DS}
    labs = defaultdict(set)
    for r in kept:
        labs[(r["dataset"], r["cluster"])].add(r["label"])
    cohort = sorted((r for r in kept if labs[(r["dataset"], r["cluster"])] == {0, 1}), key=lambda r: r["csv_row"])
    sota = {(ORIGIN[r["origin"]], doc_id(r["doc"]), r["summary"])
            for r in csv.DictReader(open(SOTA_CSV, encoding="utf-8")) if r["cut"] == "test" and r["origin"] in ORIGIN}
    for r in cohort:
        r["in_sota"] = r.pop("_key") in sota
    return cohort, {"test_rows": test_rows, "conflicting_pairs_dropped": conflicts, "duplicate_rows_dropped": dups}


def jl(text):
    return [json.loads(x) for x in text.splitlines() if x.strip()]


def load(inp, a4):
    paths = {"cohort.jsonl", "base-scores.jsonl", "sota-rescore-check.json"} | {f"seeded-scores-s{s}.jsonl" for s in SEEDS}
    raw = {p: open(os.path.join(ROOT, inp, p)).read() for p in sorted(paths)}
    for p in ["results/test/base-scores.jsonl"] + [f"results/test/seeded-scores-s{s}.jsonl" for s in SEEDS] \
            + ["results/test-amendment-2/analysis.json"]:
        raw[p] = open(os.path.join(ROOT, p)).read()
    report = json.load(open(os.path.join(ROOT, a4, "analysis.json")))
    prog = jl(open(os.path.join(ROOT, a4, "progress.jsonl")).read())
    return raw, report, prog


def within(nat, edits, key, own_rng=None):
    t = defaultdict(lambda: [0, 0, 0, 0])
    for r in nat:
        t[r["cluster"]][0] += 1
        t[r["cluster"]][1] += caught(r["score"])
    for r in edits:
        t[r["cluster"]][2] += 1
        t[r["cluster"]][3] += caught(r["score"])
    docs = sorted(c for c, v in t.items() if v[0] > 0 and v[2] > 0)
    K = len(docs)
    M = np.array([t[c] for c in docs], float).reshape(K, 4)
    out = {"overlap_documents": K, "natural_errors": int(M[:, 0].sum()), "natural_caught": int(M[:, 1].sum()),
           "seeded_edits": int(M[:, 2].sum()), "seeded_caught": int(M[:, 3].sum())}
    out["above_floor"] = (K >= FLOOR["documents"] and out["natural_errors"] >= FLOOR["natural_errors"]
                          and out["seeded_edits"] >= FLOOR["seeded_edits"])
    if K == 0:
        out.update({"gap_doc_weighted": None, "gap_pooled": None})
        return out, None, None
    out["natural_recall"] = out["natural_caught"] / out["natural_errors"]
    out["seeded_recall"] = out["seeded_caught"] / out["seeded_edits"]
    d = M[:, 3] / M[:, 2] - M[:, 1] / M[:, 0]
    out["gap_doc_weighted"] = float(d.mean())
    out["gap_pooled"] = out["seeded_recall"] - out["natural_recall"]
    rng = np.random.default_rng(key)
    dw, po = np.empty(N_BOOT), np.empty(N_BOOT)
    for b in range(N_BOOT):
        i = rng.integers(0, K, K)
        dw[b] = d[i].mean()
        s = M[i].sum(0)
        po[b] = s[3] / s[2] - s[1] / s[0]
    own = None
    if own_rng is not None:  # weights form: each resample is a count vector over the K documents
        W = np.stack([np.bincount(own_rng.integers(0, K, K), minlength=K) for _ in range(N_BOOT)]).astype(float)
        with np.errstate(all="ignore"):  # Accelerate matmul raises spurious flags; finiteness is checked below
            S = W @ M
            own = (W @ d / K, S[:, 3] / S[:, 2] - S[:, 1] / S[:, 0])
        if not (np.isfinite(own[0]).all() and np.isfinite(own[1]).all()):
            raise ValueError("non-finite own-stream resample")
    return out, (dw, po), own


def verdict(out, ci, ref):
    if not out["above_floor"] or out["gap_doc_weighted"] is None:
        return BELOW
    lo, hi = ci
    if not (lo > 0 or hi < 0):
        return "interval includes 0"
    return "holds the dataset sign" if np.sign(out["gap_doc_weighted"]) == np.sign(ref) else "reverses the dataset sign"


def recompute(raw, report, prog, chk, inp, a4, cohort_ref, intervals=True):
    rec = {}
    cohort, base = jl(raw["cohort.jsonl"]), jl(raw["base-scores.jsonl"])
    a2 = json.loads(raw["results/test-amendment-2/analysis.json"])

    # seals, csv, inputs
    for sp in SEALS:
        seal = json.load(open(os.path.join(ROOT, sp)))
        for p, h in seal["files"].items():
            chk(f"seal {sp} {p}", file_sha(os.path.join(ROOT, p)) == h, "", kind="hash")
    chk("full csv sha256", file_sha(FULL_CSV) == FULL_SHA, "", kind="hash")
    rin = report.get("inputs", {})
    for p in raw:
        key = p if p.startswith("results/test-amendment-2") else (None if p.startswith("results/") else p)
        if key:
            chk(f"report input sha256 {key}", sha(raw[key]) == rin.get(key), "", kind="hash")
    chk("progress input hashes equal report inputs", prog and prog[0].get("sha256") == rin, "", kind="hash")
    chk("progress ends done", prog and prog[-1].get("stage") == "done", prog[-1] if prog else None)
    chk("n_boot", report.get("n_boot") == N_BOOT, report.get("n_boot"))
    chk("threshold", report.get("threshold") == T, report.get("threshold"))
    chk("floor", report.get("floor") == FLOOR, report.get("floor"))

    # cohort against the csv rebuild
    ref_rows, ref_counts = cohort_ref
    want = {r["uid"]: r for r in ref_rows}
    got = {r["uid"]: r for r in cohort}
    chk("cohort uids unique", len(got) == len(cohort), len(cohort))
    chk("cohort uid set equals csv rebuild", set(got) == set(want), f"{len(set(got) ^ set(want))} differ")
    bad = [u for u in set(got) & set(want) if any(got[u][k] != want[u][k] for k in
                                                   ("dataset", "cluster", "label", "csv_row", "model_name", "source_benchmark"))
           or (got[u]["sota_uid"] is not None) != want[u]["in_sota"]]
    chk("cohort fields equal csv rebuild (document, label, row, system, SOTA membership)", not bad, bad[:3])
    chk("csv rebuild drops 1 conflicting pair", ref_counts["conflicting_pairs_dropped"] == 1, ref_counts)
    for d in DS:
        rs = [r for r in ref_rows if r["dataset"] == d]
        got_counts = {"test_rows": ref_counts["test_rows"][d], "documents": len({r["cluster"] for r in rs}), "rows": len(rs),
                      "natural_errors": sum(r["label"] == 0 for r in rs), "supported_claims": sum(r["label"] == 1 for r in rs),
                      "rows_in_sota_file": sum(r["in_sota"] for r in rs)}
        for k, v in STATED[d].items():
            chk(f"AMENDMENT-4 stated count {d} {k}", got_counts[k] == v, f"csv {got_counts[k]} stated {v}")
    sota_base = {r["uid"]: r for r in jl(raw["results/test/base-scores.jsonl"])}
    link = all(r["sota_uid"] is None or (r["sota_uid"] in sota_base and sota_base[r["sota_uid"]]["dataset"] == r["dataset"]
                                         and sota_base[r["sota_uid"]]["cluster"] == r["cluster"]
                                         and sota_base[r["sota_uid"]]["label"] == r["label"]) for r in cohort)
    chk("every sota_uid is a sealed base row with the same dataset, document and label", link)
    chk("sota_uid values unique", len({r["sota_uid"] for r in cohort if r["sota_uid"]}) == sum(r["sota_uid"] is not None for r in cohort))

    # base scores
    meta = got
    b_by = {r["uid"]: r for r in base}
    chk("base rows equal cohort rows", set(b_by) == set(meta) and len(base) == len(cohort), len(base))
    chk("base dataset, document and label equal cohort",
        all(u in meta and all(b_by[u][k] == meta[u][k] for k in ("dataset", "cluster", "label")) for u in b_by))
    chk("base scores in [0, 1]", all(0 <= r["score"] <= 1 for r in base))
    diffs = [abs(b_by[r["uid"]]["score"] - sota_base[r["sota_uid"]]["score"]) for r in cohort
             if r["sota_uid"] in sota_base and r["uid"] in b_by]
    flips = sum((b_by[r["uid"]]["score"] > T) != (sota_base[r["sota_uid"]]["score"] > T) for r in cohort
                if r["sota_uid"] in sota_base and r["uid"] in b_by)
    rc = {"n_compared": len(diffs), "max_abs_diff": max(diffs) if diffs else None,
          "n_above_tolerance": sum(x > RESCORE_TOL for x in diffs), "tolerance": RESCORE_TOL, "decision_flips": flips}
    srep = json.loads(raw["sota-rescore-check.json"])
    for k, v in rc.items():
        chk.close(f"sota rescore {k}", v, srep.get(k)) if k == "max_abs_diff" else chk(f"sota rescore {k}", srep.get(k) == v, f"got {v} reported {srep.get(k)}")
    chk("report sota_rescore_check equals file", report.get("sota_rescore_check") == srep)
    rec["sota_rescore_check"] = rc

    # report cohort block
    for d in DS:
        rs = [r for r in cohort if r["dataset"] == d]
        cb = {"rows": len(rs), "documents": len({r["cluster"] for r in rs}), "natural_errors": sum(r["label"] == 0 for r in rs),
              "supported_claims": sum(r["label"] == 1 for r in rs), "rows_in_sota_file": sum(r["sota_uid"] is not None for r in rs),
              "supported_accepted": sum(r["label"] == 1 and not caught(r["score"]) for r in base if r["dataset"] == d)}
        rcb = report.get("cohort", {}).get(d, {})
        for k, v in cb.items():
            chk(f"cohort block {d} {k}", rcb.get(k) == v, f"got {v} reported {rcb.get(k)}")
        rec.setdefault("cohort", {})[d] = cb

    # reference gaps from the sealed SOTA run
    sota_nat = [r for r in sota_base.values() if r["label"] == 0]
    ref = {}
    for s in SEEDS:
        acc = jl(raw[f"results/test/seeded-scores-s{s}.jsonl"])
        ref[s] = {}
        for d in DS:
            nn = [r for r in sota_nat if r["dataset"] == d]
            ee = [r for r in acc if r["dataset"] == d]
            ref[s][d] = sum(caught(r["score"]) for r in ee) / len(ee) - sum(caught(r["score"]) for r in nn) / len(nn)
            chk.close(f"s{s} reference gap {d} equals AMENDMENT-2 accepted_gap", ref[s][d],
                      a2["seeds"][str(s)]["per_dataset"][d]["accepted_gap"])
    rec["reference_gaps"] = {str(s): ref[s] for s in SEEDS}

    accepted_src = {u for u, r in b_by.items() if r["label"] == 1 and not caught(r["score"])}
    stability = defaultdict(lambda: {"verdicts": [], "gaps": []})
    rec["seeds"] = {}
    nat_all = [r for r in base if r["label"] == 0]
    for s in SEEDS:
        tag = f"s{s}"
        ed = jl(raw[f"seeded-scores-s{s}.jsonl"])
        chk(f"{tag} edit uids unique", len({r["uid"] for r in ed}) == len(ed), len(ed))
        ok = all(r.get("source_uid") in accepted_src and r["label"] == 0 and r["edit"] in TYPES
                 and r["dataset"] == meta[r["source_uid"]]["dataset"] and r["cluster"] == meta[r["source_uid"]]["cluster"]
                 and r["uid"] == f'{r["source_uid"]}:{r["edit"]}:s{s}' and 0 <= r["score"] <= 1 for r in ed)
        chk(f"{tag} every edit has an accepted supported source in the same document", ok)
        chk(f"{tag} at most one edit per source and type", len({(r["source_uid"], r["edit"]) for r in ed}) == len(ed))
        rs = report.get("seeds", {}).get(str(s), {})
        srec = {}
        own = np.random.Generator(np.random.PCG64(31337 + s)) if intervals else None
        for j, d in enumerate(DS):
            srec[d] = {}
            for k, st in enumerate(STRATA):
                ins = (lambda u: True) if st == "all_groups" else \
                      (lambda u, st=st: (meta[u]["sota_uid"] is None) == (st == "not_in_sota_file"))
                nat = [r for r in nat_all if r["dataset"] == d and ins(r["uid"])]
                arms = {"accepted": ([r for r in ed if r["dataset"] == d and ins(r["source_uid"])], [s, j, k])}
                if st == "all_groups":
                    arms["accepted_entity_excluded"] = ([r for r in arms["accepted"][0] if r["edit"] != "entity"], [s, j, k, 1])
                for arm, (edits, key) in arms.items():
                    name = f"{st}|{arm}"
                    out, spec, ownb = within(nat, edits, key, own)
                    ci = pct(spec[0]) if spec else None
                    v = verdict(out, ci, ref[s][d])
                    rw = rs.get(d, {}).get(name, {})
                    lab = f"{tag} {d} {name}"
                    for f in ("overlap_documents", "natural_errors", "natural_caught", "seeded_edits", "seeded_caught", "above_floor"):
                        chk(f"{lab} {f}", rw.get(f) == out[f], f"got {out[f]} reported {rw.get(f)}")
                    for f in ("natural_recall", "seeded_recall", "gap_doc_weighted", "gap_pooled"):
                        chk.close(f"{lab} {f}", out.get(f), rw.get(f))
                    chk.close(f"{lab} reference gap", ref[s][d], rw.get("reference_sota_dataset_level_gap"))
                    et = {t: sum(r["edit"] == t for r in edits) for t in TYPES}
                    chk(f"{lab} edit_types", rw.get("edit_types") == et, f"got {et} reported {rw.get('edit_types')}")
                    chk(f"{lab} verdict", rw.get("verdict") == v, f"got {v} reported {rw.get('verdict')}")
                    for i, f in ((0, "gap_doc_weighted_ci95"), (1, "gap_pooled_ci95")):
                        chk.interval(f"{lab} {f} (named stream)", pct(spec[i]) if spec else None, rw.get(f, [9, 9]), EXACT)
                        if ownb is not None:
                            chk.interval(f"{lab} {f} (own stream)", pct(ownb[i]), rw.get(f, [9, 9]), CI_TOL)
                    v_own = verdict(out, pct(ownb[0]), ref[s][d]) if ownb is not None else None
                    stability[f"{d}|{name}"]["verdicts"].append(v)
                    if out["gap_doc_weighted"] is not None:
                        stability[f"{d}|{name}"]["gaps"].append(out["gap_doc_weighted"])
                    srec[d][name] = out | {"verdict": v, "gap_doc_weighted_ci95": ci,
                                           "gap_doc_weighted_ci95_own_stream": pct(ownb[0]) if ownb is not None else None,
                                           "verdict_own_stream": v_own, "edit_types": et}
                chk(f"{tag} {d} {st} report keys", set(rs.get(d, {})) >= {f"{st}|{a}" for a in arms}, sorted(rs.get(d, {})))
        rec["seeds"][str(s)] = srec

    for key, v in stability.items():
        rsv = report.get("seed_stability", {}).get(key, {})
        chk(f"seed_stability {key} verdicts", rsv.get("verdicts") == v["verdicts"], rsv.get("verdicts"))
        chk(f"seed_stability {key} same_verdict_all_seeds", rsv.get("same_verdict_all_seeds") == (len(set(v["verdicts"])) == 1))
        chk.close(f"seed_stability {key} gap_min", min(v["gaps"]) if v["gaps"] else None, rsv.get("gap_min"))
        chk.close(f"seed_stability {key} gap_max", max(v["gaps"]) if v["gaps"] else None, rsv.get("gap_max"))
    rec["seed_stability"] = {k: {"verdicts": v["verdicts"], "same_verdict_all_seeds": len(set(v["verdicts"])) == 1}
                             for k, v in stability.items()}
    rec["primary_seed0"] = {d: {f: rec["seeds"]["0"][d]["all_groups|accepted"][f] for f in
                                ("overlap_documents", "natural_errors", "seeded_edits", "gap_doc_weighted",
                                 "gap_doc_weighted_ci95", "gap_doc_weighted_ci95_own_stream", "verdict", "verdict_own_stream")}
                            for d in DS}
    return rec


def corruptions(raw, report, prog, inp, a4, cohort_ref):
    tests = []

    def run(name, mutate_raw=None, mutate_report=None):
        r2, rep2 = dict(raw), copy.deepcopy(report)
        if mutate_raw:
            mutate_raw(r2)
        if mutate_report:
            mutate_report(rep2)
        chk = Check()
        try:
            recompute(r2, rep2, prog, chk, inp, a4, cohort_ref, intervals=False)
        except Exception as e:  # a crash on corrupt input counts as rejection
            chk("crash", False, repr(e))
        fails = chk.failed
        tests.append({"name": name, "rejected": bool(fails), "failed_checks": len(fails),
                      "failed_content_checks": sum(f["kind"] == "content" for f in fails),
                      "first_failures": [f["name"] for f in fails[:4]]})

    base, ed0 = jl(raw["base-scores.jsonl"]), jl(raw["seeded-scores-s0.jsonl"])
    nat_docs = {r["cluster"] for r in base if r["label"] == 0 and r["dataset"] == "AggreFact-CNN"}
    target = sorted(nat_docs & {r["cluster"] for r in ed0 if r["dataset"] == "AggreFact-CNN"})[0]

    def edit_lines(path, pred, fn):
        def m(r2):
            out, done = [], False
            for line in r2[path].splitlines():
                o = json.loads(line)
                if not done and pred(o):
                    done, o = True, fn(o)
                if o is not None:
                    out.append(json.dumps(o))
            r2[path] = "\n".join(out) + "\n"
        return m

    def reorder(r2):
        ls = r2["base-scores.jsonl"].splitlines()
        random.Random(1).shuffle(ls)
        r2["base-scores.jsonl"] = "\n".join(ls) + "\n"

    def tamper(rep):
        rep["seeds"]["0"]["AggreFact-CNN"]["all_groups|accepted"]["gap_doc_weighted"] += 0.01

    run("reorder base rows", reorder)
    run("score change: a natural error in an AggreFact-CNN overlap document moved across 0.5",
        edit_lines("base-scores.jsonl", lambda o: o["cluster"] == target and o["label"] == 0,
                   lambda o: {**o, "score": 0.9 if o["score"] <= T else 0.1}))
    run("membership change: one seed-0 edit dropped from an overlap document",
        edit_lines("seeded-scores-s0.jsonl", lambda o: o["cluster"] == target, lambda o: None))
    run("label flip: one supported AggreFact-CNN claim in an overlap document relabelled 0",
        edit_lines("base-scores.jsonl", lambda o: o["cluster"] == target and o["label"] == 1, lambda o: {**o, "label": 0}))
    run("stratum change: one cohort row in the SOTA file marked as not in it",
        edit_lines("cohort.jsonl", lambda o: o["sota_uid"] is not None, lambda o: {**o, "sota_uid": None}))
    run("document change: one AggreFact-XSum natural error given another document id",
        edit_lines("base-scores.jsonl", lambda o: o["dataset"] == "AggreFact-XSum" and o["label"] == 0,
                   lambda o: {**o, "cluster": "0" * 16}))
    run("tampered reported value: seed-0 AggreFact-CNN primary gap plus 0.01", mutate_report=tamper)
    return tests


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="results/test-amendment-4")
    ap.add_argument("--a4", default="results/test-amendment-4-analysis")
    ap.add_argument("--out", default="results/amendment-4-validation.json")
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    out = a.out if os.path.isabs(a.out) else os.path.join(ROOT, a.out)
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {a.out}")
    raw, report, prog = load(a.inp, a.a4)
    cohort_ref = rebuild_cohort()
    chk = Check()
    rec = recompute(raw, report, prog, chk, a.inp, a.a4, cohort_ref)
    tests = corruptions(raw, report, prog, a.inp, a.a4, cohort_ref)
    passed = not chk.failed and all(t["rejected"] for t in tests)
    inputs = {(p if p.startswith("results/") else f"{a.inp}/{p}"): sha(v) for p, v in raw.items()}
    inputs[f"{a.a4}/analysis.json"] = file_sha(os.path.join(ROOT, a.a4, "analysis.json"))
    inputs["cache aggre_fact_final.csv"] = file_sha(FULL_CSV)
    inputs["cache aggre_fact_sota.csv"] = file_sha(SOTA_CSV)
    record = {"validator": "validate/validate_amendment4.py", "validator_sha256": file_sha(__file__),
              "checked": f"{a.a4}/analysis.json", "scores_from": a.inp,
              "written_from": ["AMENDMENT-4.md", "AMENDMENT-3.md", "PROTOCOL.md", "pinned AggreFact csv files", "raw score files"],
              "imports_producer": False, "inputs": inputs, "passed": passed,
              "n_checks": len(chk.items), "n_failed": len(chk.failed),
              "tolerances": {"counts, points, verdicts": EXACT, "intervals, named stream": EXACT,
                             "intervals, own stream PCG64 31337+seed": CI_TOL, "rescoring check": RESCORE_TOL},
              "failed": chk.failed, "checks": chk.items, "corruption_tests": tests, "recomputed": rec}
    with open(out, "w") as f:
        json.dump(record, f, indent=1)
    print(f"passed={passed} checks={len(chk.items)} failed={len(chk.failed)} "
          f"corruptions rejected={sum(t['rejected'] for t in tests)}/{len(tests)}")
    for c in chk.failed[:20]:
        print("FAIL", c["name"], c["detail"])
    print(json.dumps(rec["primary_seed0"], indent=1))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
