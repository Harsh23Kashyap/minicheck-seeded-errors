"""Second implementation of the AMENDMENT-3 analysis (results/test-amendment-3/analysis.json).

Written from AMENDMENT-3.md, AMENDMENT-2.md, PROTOCOL.md and the raw score files only; imports nothing
from src/ or scripts/. A claim is caught when its score is at or below 0.5 (PROTOCOL.md Primary
endpoint). Natural errors are base rows with label 0; accepted-source edits are the rows of
results/test/seeded-scores-s<k>.jsonl; rejected-source edits are the rows of
results/test-amendment-2/seeded-rejected-scores-s<k>.jsonl. A document is a cluster id.

Checks, per edit seed 0 to 4:
- every count and point value (overlap counts, within-document document-weighted and pooled gaps,
  dataset-level gaps with and without entity swaps, macro gaps, AggreFact-CNN minus WiCE, verdicts,
  seed stability, judge truncation counts) must match exactly (1e-9); Wilson intervals within 1e-6;
- within-document intervals twice: once with the resampling stream AMENDMENT-3.md names
  (numpy default_rng([edit seed, dataset index]), integers(0, K, K) per resample over the sorted
  cluster ids), which must match exactly, and once with this file's own stream (PCG64 15485863 plus
  the edit seed), which must agree within CI_TOL_WITHIN because the resampled gaps take few values;
- dataset-level intervals with this file's own stream (PCG64 7927 plus the edit seed, documents drawn
  jointly over the clusters that hold a natural error or an accepted-source edit), within CI_TOL_GAP.
Identities: row counts, unique ids, test split, labels, source rows, cluster agreement between an edit
and its source, clusters disjoint across datasets, input hashes against the report and the seal.
Planted corruptions (row reorder, score change, two membership changes, label flip, judge truncation
flip, a tampered reported value) must each be rejected.

Usage: validate_amendment3.py [--a3 results/test-amendment-3] [--out results/amendment-3-validation.json]
"""
import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = (0, 1, 2, 3, 4)
DS = ("AggreFact-CNN", "AggreFact-XSum", "WiCE")
TYPES = ("number", "date", "entity", "negation")
T = 0.5
N_BOOT = 10000
EXACT = 1e-9
WILSON_TOL = 1e-6
CI_TOL_GAP = 0.02      # dataset-level gap and macro interval endpoints, absolute
CI_TOL_WITHIN = 0.08   # within-document endpoints on 13 to 20 documents, own stream, absolute
FLOOR = {"documents": 20, "natural_errors": 30, "seeded_edits": 30}
NATURAL_TOTAL = {"AggreFact-CNN": 57, "AggreFact-XSum": 273, "WiCE": 247}
BASE_N, ACC_N, REJ_N, JUDGE_N = 1475, 1696, 375, 200
CONSTRUCTIONS = ("accepted", "accepted_entity_excluded", "unfiltered")
BELOW = "below floor, descriptive only"


def caught(score):
    return score <= T


def wilson(k, n, z=1.959963984540054):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [c - h, c + h]


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def file_sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def pct(x):
    x = np.asarray(x, float)
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


class Check:
    def __init__(self):
        self.items = []

    def __call__(self, name, ok, detail="", kind="content"):
        self.items.append({"name": name, "ok": bool(ok), "kind": kind, "detail": str(detail)[:300]})

    def close(self, name, got, want, tol=EXACT):
        try:
            ok = abs(float(got) - float(want)) <= tol
        except (TypeError, ValueError):
            ok = False
        self(name, ok, f"got {got} reported {want}")

    def interval(self, name, got, want, tol):
        try:
            ok = len(want) == 2 and all(abs(g - w) <= tol for g, w in zip(got, want))
        except TypeError:
            ok = False
        self(name, ok, f"second implementation [{got[0]:.4f}, {got[1]:.4f}] reported {want}")

    @property
    def failed(self):
        return [c for c in self.items if not c["ok"]]


INPUT_PATHS = (["results/test/base-scores.jsonl"]
               + [f"results/test/seeded-scores-s{s}.jsonl" for s in SEEDS]
               + [f"results/test-amendment-2/seeded-rejected-scores-s{s}.jsonl" for s in SEEDS]
               + ["results/test-amendment-2/judge-marks.jsonl", "results/test-amendment-2/analysis.json"])


def load(a3):
    raw = {p: open(os.path.join(ROOT, p)).read() for p in INPUT_PATHS}
    report = json.load(open(os.path.join(ROOT, a3, "analysis.json")))
    return raw, report


def parse(raw):
    rows = lambda p: [json.loads(x) for x in raw[p].splitlines() if x.strip()]
    data = {"base": rows("results/test/base-scores.jsonl"), "judge": rows("results/test-amendment-2/judge-marks.jsonl"),
            "a2": json.loads(raw["results/test-amendment-2/analysis.json"])}
    for s in SEEDS:
        data[f"A{s}"] = rows(f"results/test/seeded-scores-s{s}.jsonl")
        data[f"R{s}"] = rows(f"results/test-amendment-2/seeded-rejected-scores-s{s}.jsonl")
    return data


def doc_table(nat, edits):
    """Per document of one dataset: (natural n, natural caught, edit n, edit caught)."""
    t = defaultdict(lambda: [0, 0, 0, 0])
    for r in nat:
        t[r["cluster"]][0] += 1
        t[r["cluster"]][1] += caught(r["score"])
    for r in edits:
        t[r["cluster"]][2] += 1
        t[r["cluster"]][3] += caught(r["score"])
    return t


def within(nat, edits, seed, di, own_rng=None):
    t = doc_table(nat, edits)
    docs = sorted(c for c, v in t.items() if v[0] > 0 and v[2] > 0)
    K = len(docs)
    M = np.array([t[c] for c in docs], float).reshape(K, 4)
    out = {"overlap_documents": K, "natural_errors": int(M[:, 0].sum()), "natural_caught": int(M[:, 1].sum()),
           "seeded_edits": int(M[:, 2].sum()), "seeded_caught": int(M[:, 3].sum())}
    out["above_floor"] = (K >= FLOOR["documents"] and out["natural_errors"] >= FLOOR["natural_errors"]
                          and out["seeded_edits"] >= FLOOR["seeded_edits"])
    if K == 0:
        return out, None, None
    out["natural_recall"] = out["natural_caught"] / out["natural_errors"]
    out["seeded_recall"] = out["seeded_caught"] / out["seeded_edits"]
    d = M[:, 3] / M[:, 2] - M[:, 1] / M[:, 0]
    out["gap_doc_weighted"] = float(d.mean())
    out["gap_pooled"] = out["seeded_recall"] - out["natural_recall"]

    def boot(draw):
        dw, po = np.empty(N_BOOT), np.empty(N_BOOT)
        for b in range(N_BOOT):
            i = draw()
            dw[b] = d[i].mean()
            s = M[i].sum(0)
            po[b] = s[3] / s[2] - s[1] / s[0]
        return dw, po

    rng = np.random.default_rng([seed, di])
    spec = boot(lambda: rng.integers(0, K, K))
    own = boot(lambda: own_rng.integers(0, K, K)) if own_rng is not None else None
    return out, spec, own


def cluster_matrix(nat, acc, clusters):
    idx = {c: i for i, c in enumerate(clusters)}
    cols = {}
    for d in DS:
        for name, items in (("nat", [r for r in nat if r["dataset"] == d]),
                            ("acc", [r for r in acc if r["dataset"] == d]),
                            ("accx", [r for r in acc if r["dataset"] == d and r["edit"] != "entity"])):
            n, c = np.zeros(len(clusters)), np.zeros(len(clusters))
            for r in items:
                n[idx[r["cluster"]]] += 1
                c[idx[r["cluster"]]] += caught(r["score"])
            cols[(name, d)] = (n, c)
    return cols


def recompute(data, raw, report, chk, a3, intervals=True):
    rec = {}
    base, judge, a2 = data["base"], data["judge"], data["a2"]

    # inputs: hashes against the report, and the seal
    for p in INPUT_PATHS:
        chk(f"input sha256 {p}", sha(raw[p]) == report.get("inputs", {}).get(p), "", kind="hash")
    seal = json.load(open(os.path.join(ROOT, "results/freeze-amendment-3.json")))
    for p, h in seal["files"].items():
        chk(f"seal {p}", file_sha(os.path.join(ROOT, p)) == h, "", kind="hash")
    chk("n_boot", report.get("n_boot") == N_BOOT, report.get("n_boot"))
    chk("threshold", report.get("threshold") == T, report.get("threshold"))
    chk("floor", report.get("floor") == FLOOR, report.get("floor"))

    # identities and splits
    chk("base rows", len(base) == BASE_N, len(base))
    chk("base uids unique", len({r["uid"] for r in base}) == len(base))
    chk("base all test split", all(":test:" in r["uid"] and r["uid"].split(":")[0] == r["dataset"] for r in base))
    chk("base labels 0 or 1", all(r["label"] in (0, 1) for r in base))
    chk("base datasets", {r["dataset"] for r in base} == set(DS))
    by_uid = {r["uid"]: r for r in base}
    ds_of = defaultdict(set)
    for r in base:
        ds_of[r["cluster"]].add(r["dataset"])
    multi = sum(len(v) > 1 for v in ds_of.values())
    chk("clusters in more than one dataset", multi == report.get("clusters_in_more_than_one_dataset"), multi)
    nat = [r for r in base if r["label"] == 0]
    for d in DS:
        n = sum(r["dataset"] == d for r in nat)
        chk(f"natural errors {d}", n == NATURAL_TOTAL[d], n)

    stability = defaultdict(lambda: {"verdicts": [], "gaps": []})
    rec["seeds"] = {}
    for s in SEEDS:
        rs = report.get("seeds", {}).get(str(s), {})
        acc, rej = data[f"A{s}"], data[f"R{s}"]
        tag = f"s{s}"
        chk(f"{tag} accepted-source edit rows", len(acc) == ACC_N, len(acc))
        chk(f"{tag} rejected-source edit rows", len(rej) == REJ_N, len(rej))
        chk(f"{tag} edit uids unique", len({r["uid"] for r in acc + rej}) == len(acc) + len(rej))
        ok_src = True
        for r, want_acc in [(r, True) for r in acc] + [(r, False) for r in rej]:
            src = by_uid.get(r["source_uid"])
            ok_src &= (src is not None and src["label"] == 1 and src["cluster"] == r["cluster"]
                       and src["dataset"] == r["dataset"] and r["label"] == 0 and r["edit"] in TYPES
                       and r["uid"] == f'{r["source_uid"]}:{r["edit"]}:s{s}'
                       and (not caught(src["score"])) == want_acc)
        chk(f"{tag} every edit has a supported source in the same document, accepted or rejected as filed", ok_src)
        srec = {"overlap_counts": {}, "within_document": {}, "dataset_level": {}}

        # 1. overlap counts
        for d in DS:
            bd = [r for r in base if r["dataset"] == d]
            nd = {r["cluster"] for r in nat if r["dataset"] == d}
            ad = {r["cluster"] for r in acc if r["dataset"] == d}
            anyd = ad | {r["cluster"] for r in rej if r["dataset"] == d}
            oc = {"documents": len({r["cluster"] for r in bd}), "documents_with_natural_error": len(nd),
                  "documents_with_supported_claim": len({r["cluster"] for r in bd if r["label"] == 1}),
                  "documents_with_accepted_source_edit": len(ad),
                  "documents_with_both_natural_and_accepted_edit": len(nd & ad),
                  "documents_with_both_natural_and_any_edit": len(nd & anyd),
                  "natural_errors_in_overlap": sum(1 for r in nat if r["dataset"] == d and r["cluster"] in ad),
                  "natural_errors_total": sum(1 for r in nat if r["dataset"] == d)}
            ro = rs.get("overlap_counts", {}).get(d, {})
            for k, v in oc.items():
                chk(f"{tag} overlap {d} {k}", ro.get(k) == v, f"got {v} reported {ro.get(k)}")
            srec["overlap_counts"][d] = oc

        # 3. dataset level, points exact, intervals from this file's stream
        clusters = sorted({r["cluster"] for r in nat + acc})
        cols = cluster_matrix(nat, acc, clusters)
        dl = rs.get("dataset_level", {})
        pts = {}
        for arm, key in (("acc", "all_types"), ("accx", "entity_excluded")):
            pts[arm] = {}
            for d in DS:
                nn, nc = cols[("nat", d)]
                en, ec = cols[(arm, d)]
                g = ec.sum() / en.sum() - nc.sum() / nn.sum()
                pts[arm][d] = g
                rd = dl.get(key, {}).get(d, {})
                chk(f"{tag} {key} {d} seeded_n", rd.get("seeded_n") == en.sum(), f"got {en.sum()} reported {rd.get('seeded_n')}")
                chk.close(f"{tag} {key} {d} natural_recall", nc.sum() / nn.sum(), rd.get("natural_recall"))
                chk.close(f"{tag} {key} {d} seeded_recall", ec.sum() / en.sum(), rd.get("seeded_recall"))
                chk.close(f"{tag} {key} {d} gap", g, rd.get("gap"))
            m = float(np.mean([pts[arm][d] for d in DS]))
            mk = "macro_" + key
            chk.close(f"{tag} {mk}", m, dl.get(mk, {}).get("macro"))
            srec["dataset_level"][key] = {d: pts[arm][d] for d in DS} | {"macro": m}
        for d in DS:
            chk.close(f"{tag} all_types {d} gap equals AMENDMENT-2 accepted_gap", pts["acc"][d],
                      a2["seeds"][str(s)]["per_dataset"][d]["accepted_gap"])
        chk(f"{tag} amendment2_check_max_abs_diff at most 0.005", (rs.get("amendment2_check_max_abs_diff") or 1) <= 0.005,
            rs.get("amendment2_check_max_abs_diff"))
        cmw = rs.get("cnn_minus_wice", {})
        for arm, key in (("acc", "dataset_level_accepted"), ("accx", "dataset_level_accepted_entity_excluded")):
            chk.close(f"{tag} cnn_minus_wice {key} point", pts[arm]["AggreFact-CNN"] - pts[arm]["WiCE"], cmw.get(key, {}).get("point"))
        if intervals:
            rng = np.random.Generator(np.random.PCG64(7927 + s))
            W = np.empty((N_BOOT, len(clusters)), np.float32)
            for b in range(N_BOOT):
                W[b] = np.bincount(rng.integers(0, len(clusters), len(clusters)), minlength=len(clusters))
            with np.errstate(all="ignore"):
                gb = {}
                for arm, key in (("acc", "all_types"), ("accx", "entity_excluded")):
                    gb[arm] = {}
                    for d in DS:
                        nn, nc = cols[("nat", d)]
                        en, ec = cols[(arm, d)]
                        gb[arm][d] = (W @ ec) / (W @ en) - (W @ nc) / (W @ nn)
                        chk.interval(f"{tag} {key} {d} gap_ci95 (own stream)", pct(gb[arm][d]),
                                     dl.get(key, {}).get(d, {}).get("gap_ci95", [9, 9]), CI_TOL_GAP)
                    mb = np.mean([gb[arm][d] for d in DS], 0)
                    chk.interval(f"{tag} macro_{key} ci95 (own stream)", pct(mb),
                                 dl.get("macro_" + key, {}).get("macro_ci95", [9, 9]), CI_TOL_GAP)
                for arm, key in (("acc", "dataset_level_accepted"), ("accx", "dataset_level_accepted_entity_excluded")):
                    diff = gb[arm]["AggreFact-CNN"] - gb[arm]["WiCE"]
                    ci = pct(diff)
                    chk.interval(f"{tag} cnn_minus_wice {key} ci95 (own stream)", ci, cmw.get(key, {}).get("ci95", [9, 9]), CI_TOL_GAP)
                    srec["dataset_level"][key.replace("dataset_level_", "cnn_minus_wice_") + "_ci95_own_stream"] = ci

        # 2. within document
        own = np.random.Generator(np.random.PCG64(15485863 + s)) if intervals else None
        wd = rs.get("within_document", {})
        spec_boot = {}
        for di, d in enumerate(DS):
            n_d = [r for r in nat if r["dataset"] == d]
            ed = {"accepted": [r for r in acc if r["dataset"] == d],
                  "accepted_entity_excluded": [r for r in acc if r["dataset"] == d and r["edit"] != "entity"],
                  "unfiltered": [r for r in acc + rej if r["dataset"] == d]}
            for con in CONSTRUCTIONS:
                out, spec, ownb = within(n_d, ed[con], s, di, own)
                rw = wd.get(d, {}).get(con, {})
                for k in ("overlap_documents", "natural_errors", "natural_caught", "seeded_edits", "seeded_caught", "above_floor"):
                    chk(f"{tag} within {d} {con} {k}", rw.get(k) == out[k], f"got {out[k]} reported {rw.get(k)}")
                for k in ("natural_recall", "seeded_recall", "gap_doc_weighted", "gap_pooled"):
                    chk.close(f"{tag} within {d} {con} {k}", out[k], rw.get(k))
                dlg = pts["accx" if con == "accepted_entity_excluded" else "acc"][d]
                chk.close(f"{tag} within {d} {con} dataset_level_gap", dlg, rw.get("dataset_level_gap"))
                if out["above_floor"]:
                    lo, hi = pct(spec[0])
                    same = np.sign(out["gap_doc_weighted"]) == np.sign(dlg)
                    verdict = ("holds the dataset's sign" if same and (lo > 0 or hi < 0) else
                               "reverses the sign" if (not same) and (lo > 0 or hi < 0) else "interval includes 0")
                else:
                    verdict = BELOW
                chk(f"{tag} within {d} {con} verdict", rw.get("verdict") == verdict, f"got {verdict} reported {rw.get('verdict')}")
                for j, k in ((0, "gap_doc_weighted_ci95"), (1, "gap_pooled_ci95")):
                    chk.interval(f"{tag} within {d} {con} {k} (AMENDMENT-3 stream)", pct(spec[j]), rw.get(k, [9, 9]), EXACT)
                    if ownb is not None:
                        chk.interval(f"{tag} within {d} {con} {k} (own stream)", pct(ownb[j]), rw.get(k, [9, 9]), CI_TOL_WITHIN)
                stability[f"{d}|{con}"]["verdicts"].append(verdict)
                stability[f"{d}|{con}"]["gaps"].append(out["gap_doc_weighted"])
                if con == "accepted":
                    spec_boot[d] = (out, spec)
                srec["within_document"].setdefault(d, {})[con] = out | {"verdict": verdict,
                                                                         "gap_doc_weighted_ci95": pct(spec[0])}
        c_out, c_spec = spec_boot["AggreFact-CNN"]
        w_out, w_spec = spec_boot["WiCE"]
        wdiff = cmw.get("within_document_accepted", {})
        chk.close(f"{tag} cnn_minus_wice within_document point", c_out["gap_doc_weighted"] - w_out["gap_doc_weighted"], wdiff.get("point"))
        chk.interval(f"{tag} cnn_minus_wice within_document ci95 (AMENDMENT-3 stream)", pct(c_spec[0] - w_spec[0]),
                     wdiff.get("ci95", [9, 9]), EXACT)
        chk(f"{tag} cnn_minus_wice within_document both_above_floor",
            wdiff.get("both_above_floor") == (c_out["above_floor"] and w_out["above_floor"]), wdiff.get("both_above_floor"))
        rec["seeds"][str(s)] = srec

    for key, v in stability.items():
        rsv = report.get("seed_stability", {}).get(key, {})
        chk(f"seed_stability {key} verdicts", rsv.get("verdicts") == v["verdicts"], rsv.get("verdicts"))
        chk(f"seed_stability {key} same_verdict_all_seeds", rsv.get("same_verdict_all_seeds") == (len(set(v["verdicts"])) == 1))
        chk.close(f"seed_stability {key} gap_min", min(v["gaps"]), rsv.get("gap_min"))
        chk.close(f"seed_stability {key} gap_max", max(v["gaps"]), rsv.get("gap_max"))

    # 5. judge truncation
    rj = report.get("judge_truncation", {})
    chk("judge rows", len(judge) == JUDGE_N, len(judge))
    s0 = {r["uid"]: r for r in data["A0"]}
    chk("every judged edit is a seed-0 accepted-source edit", all(r["uid"] in s0 for r in judge))
    tr = sum(bool(r["doc_truncated"]) for r in judge)
    pf = sum(not r["parse_ok"] for r in judge)
    chk("judge n_judged", rj.get("n_judged") == len(judge), rj.get("n_judged"))
    chk("judge doc_truncated", rj.get("doc_truncated") == tr, f"got {tr} reported {rj.get('doc_truncated')}")
    chk("judge parse_failures", rj.get("parse_failures") == pf, f"got {pf} reported {rj.get('parse_failures')}")
    chk.close("judge truncation_rate", tr / len(judge), rj.get("truncation_rate"))
    chk.interval("judge truncation_wilson95", wilson(tr, len(judge)), rj.get("truncation_wilson95", [9, 9]), WILSON_TOL)
    by = {}
    for d in DS:
        jd = [r for r in judge if r["uid"].split(":")[0] == d]
        by[d] = {"n": len(jd), "doc_truncated": sum(bool(r["doc_truncated"]) for r in jd)}
        chk(f"judge by_dataset {d}", rj.get("by_dataset", {}).get(d) == by[d], f"got {by[d]} reported {rj.get('by_dataset', {}).get(d)}")
    rec["judge_truncation"] = {"n": len(judge), "doc_truncated": tr, "parse_failures": pf,
                               "wilson95": wilson(tr, len(judge)), "by_dataset": by}

    # reading rule on entity swaps, seed 0, recomputed for the findings stage
    s0r = report.get("seeds", {}).get("0", {}).get("dataset_level", {})
    rule = {}
    for d in DS:
        a, x = s0r.get("all_types", {}).get(d, {}), s0r.get("entity_excluded", {}).get(d, {})
        try:
            excl = lambda ci: ci[0] > 0 or ci[1] < 0
            rule[d] = bool(np.sign(a["gap"]) != np.sign(x["gap"]) or excl(a["gap_ci95"]) != excl(x["gap_ci95"]))
        except (KeyError, TypeError):
            rule[d] = None
    rec["gap_depends_on_entity_swaps_seed0"] = rule
    s0d = rec["seeds"]["0"]["dataset_level"]
    rec["primary_endpoint"] = s0d["all_types"]["macro"]
    rec["cnn_minus_wice_seed0"] = s0d["all_types"]["AggreFact-CNN"] - s0d["all_types"]["WiCE"]
    return rec


def corruptions(raw, report, a3):
    tests = []

    def run(name, mutate_raw=None, mutate_report=None):
        r2, rep2 = dict(raw), copy.deepcopy(report)
        if mutate_raw:
            mutate_raw(r2)
        if mutate_report:
            mutate_report(rep2)
        chk = Check()
        try:
            recompute(parse(r2), r2, rep2, chk, a3, intervals=False)
        except Exception as e:  # a crash on corrupt input counts as rejection
            chk("crash", False, repr(e))
        fails = chk.failed
        tests.append({"name": name, "rejected": bool(fails), "failed_checks": len(fails),
                      "failed_content_checks": sum(f["kind"] == "content" for f in fails),
                      "first_failures": [f["name"] for f in fails[:4]]})

    data = parse(raw)
    base_p, a0_p = "results/test/base-scores.jsonl", "results/test/seeded-scores-s0.jsonl"
    overlap = sorted({r["cluster"] for r in data["base"] if r["label"] == 0 and r["dataset"] == "AggreFact-CNN"}
                     & {r["cluster"] for r in data["A0"] if r["dataset"] == "AggreFact-CNN"})
    target = overlap[0]

    def edit_lines(path, fn):
        def m(r2):
            out = []
            for line in r2[path].splitlines():
                o = json.loads(line)
                o = fn(o)
                if o is not None:
                    out.append(json.dumps(o))
            r2[path] = "\n".join(out) + "\n"
        return m

    def reorder(r2):
        ls = r2[base_p].splitlines()
        random.Random(1).shuffle(ls)
        r2[base_p] = "\n".join(ls) + "\n"

    done = {"x": False}

    def once(pred, fn):
        done["x"] = False

        def g(o):
            if not done["x"] and pred(o):
                done["x"] = True
                return fn(o)
            return o
        return g

    run("reorder base rows", reorder)
    run("score change: a natural error in an AggreFact-CNN overlap document moved across 0.5",
        edit_lines(base_p, once(lambda o: o["cluster"] == target and o["label"] == 0,
                                lambda o: {**o, "score": 0.9 if o["score"] <= T else 0.1})))
    run("membership change: one accepted-source edit dropped from an overlap document (seed 0)",
        edit_lines(a0_p, once(lambda o: o["cluster"] == target, lambda o: None)))
    x_nat = {r["cluster"] for r in data["base"] if r["label"] == 0 and r["dataset"] == "AggreFact-XSum"}
    x_acc = {r["cluster"] for r in data["A0"] if r["dataset"] == "AggreFact-XSum"}
    x_dest = sorted(x_acc - x_nat)[0]
    run("membership change: one AggreFact-XSum natural error moved into a document that holds only edits",
        edit_lines(base_p, once(lambda o: o["dataset"] == "AggreFact-XSum" and o["label"] == 0 and o["cluster"] not in x_acc,
                                lambda o: {**o, "cluster": x_dest})))
    run("label flip: one supported AggreFact-CNN claim in an overlap document relabelled 0",
        edit_lines(base_p, once(lambda o: o["cluster"] == target and o["label"] == 1, lambda o: {**o, "label": 0})))
    run("judge truncation flag flipped on one edit",
        edit_lines("results/test-amendment-2/judge-marks.jsonl",
                   once(lambda o: True, lambda o: {**o, "doc_truncated": not o["doc_truncated"]})))

    def tamper(rep):
        rep["seeds"]["0"]["cnn_minus_wice"]["dataset_level_accepted"]["point"] += 0.01
    run("tampered reported value: seed-0 CNN minus WiCE point plus 0.01", mutate_report=tamper)
    return tests


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--a3", default="results/test-amendment-3")
    ap.add_argument("--out", default="results/amendment-3-validation.json")
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    out = os.path.join(ROOT, a.out)
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {a.out}")
    raw, report = load(a.a3)
    chk = Check()
    rec = recompute(parse(raw), raw, report, chk, a.a3)
    tests = corruptions(raw, report, a.a3)
    passed = not chk.failed and all(t["rejected"] for t in tests)
    inputs = {p: sha(raw[p]) for p in INPUT_PATHS}
    inputs[f"{a.a3}/analysis.json"] = file_sha(os.path.join(ROOT, a.a3, "analysis.json"))
    record = {"validator": "validate/validate_amendment3.py", "validator_sha256": file_sha(__file__),
              "checked": f"{a.a3}/analysis.json", "written_from": ["AMENDMENT-3.md", "AMENDMENT-2.md", "PROTOCOL.md", "raw score files"],
              "imports_producer": False, "inputs": inputs, "passed": passed,
              "n_checks": len(chk.items), "n_failed": len(chk.failed),
              "tolerances": {"counts and points": EXACT, "wilson": WILSON_TOL,
                             "within-document intervals, AMENDMENT-3 stream": EXACT,
                             "within-document intervals, own stream PCG64 15485863+seed": CI_TOL_WITHIN,
                             "dataset-level and difference intervals, own stream PCG64 7927+seed": CI_TOL_GAP},
              "failed": chk.failed, "checks": chk.items, "corruption_tests": tests, "recomputed": rec}
    with open(out, "w") as f:
        json.dump(record, f, indent=1)
    print(f"passed={passed} checks={len(chk.items)} failed={len(chk.failed)} "
          f"corruptions rejected={sum(t['rejected'] for t in tests)}/{len(tests)}")
    for c in chk.failed[:20]:
        print("FAIL", c["name"], c["detail"])
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
