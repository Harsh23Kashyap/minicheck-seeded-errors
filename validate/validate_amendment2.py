"""Second implementation of the AMENDMENT-2 analysis (results/test-amendment-2/analysis.json).

Written from AMENDMENT-2.md, PROTOCOL.md and the raw score files only; imports nothing from src/ or
scripts/. Recall is the share of unsupported claims scored at or below 0.5 (PROTOCOL.md Primary
endpoint). Every point value, count and Wilson interval is recomputed and must match exactly (1e-9).
Cluster intervals are recomputed with this file's own resampling stream (numpy PCG64, stream 7919
plus the edit seed, documents resampled jointly across the three datasets, 10,000 resamples) and must
agree within a stated tolerance, because the producer's resampling order is not reused here.
Planted corruptions (row reorder, score change, membership change, label flip, judge verdict flip,
a tampered reported value) must each be rejected.

Usage: validate_amendment2.py [--a2 results/test-amendment-2] [--out results/amendment-2-validation.json]
"""
import argparse
import copy
import csv
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = "../../cache"
AGGREFACT_CSV = os.path.join(CACHE, "src/Liyan06__AggreFact/data/aggre_fact_sota.csv")
WICE_TEST = os.path.join(CACHE, "src/ryokamoi__wice/data/entailment_retrieval/claim/test.jsonl")
FIRST_A2 = "results/test-amendment-2"
SEEDS = (0, 1, 2, 3, 4)
DS = ("AggreFact-CNN", "AggreFact-XSum", "WiCE")
TYPES = ("number", "date", "entity", "negation")
T = 0.5
N_BOOT = 10000
EXACT = 1e-9
WILSON_TOL = 1e-6  # z = 1.96 rounded differently (1.959964 vs 1.95996398) moves endpoints by about 1e-8
CI_TOL_GAP = 0.02      # interval endpoints of recalls and gaps, absolute (2 points)
CI_TOL_RATIO = 0.12    # interval endpoints of miss ratios and kappa, relative
EXPECT_REJECTED = {"AggreFact-CNN": 55, "AggreFact-XSum": 59, "WiCE": 49}


def caught(score):
    return score <= T


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return [None, None]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [c - h, c + h]


def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe))


def lines(path):
    with open(path) as f:
        return f.readlines()


def rows(ls):
    return [json.loads(x) for x in ls]


def digest(ls):
    return hashlib.sha256("".join(ls).encode()).hexdigest()


def file_digest(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load(a2):
    raw = {"base": lines("results/test/base-scores.jsonl"), "judge": lines(f"{a2}/judge-marks.jsonl"),
           "earlier": lines("private/audit-sheet-marked.jsonl")}
    for s in SEEDS:
        raw[f"A{s}"] = lines(f"results/test/seeded-scores-s{s}.jsonl")
        raw[f"R{s}"] = lines(f"{a2}/seeded-rejected-scores-s{s}.jsonl")
    report = json.load(open(f"{a2}/analysis.json"))
    sealed = json.load(open("results/test-amendment-1/summary.json"))
    gen = json.load(open(f"{a2}/generator-check.json"))
    summary_digest = file_digest("results/test-amendment-1/summary.json")
    return raw, report, sealed, gen, summary_digest


class Check:
    def __init__(self):
        self.items = []

    def __call__(self, name, ok, detail=""):
        self.items.append({"name": name, "ok": bool(ok), "detail": str(detail)[:300]})

    def close(self, name, got, want, tol=EXACT):
        if want is None or got is None:
            self(name, got is None and want is None, f"got {got} want {want}")
            return
        self(name, abs(got - want) <= tol, f"got {got:.10g} reported {want:.10g}")

    def interval(self, name, got, want, tol, relative=False):
        if relative:
            ok = all(abs(g - w) <= tol * max(abs(w), 1e-9) for g, w in zip(got, want))
        else:
            ok = all(abs(g - w) <= tol for g, w in zip(got, want))
        self(name, ok, f"second implementation [{got[0]:.4f}, {got[1]:.4f}] reported [{want[0]:.4f}, {want[1]:.4f}]")

    @property
    def failed(self):
        return [c for c in self.items if not c["ok"]]


def ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def cluster_table(nat, acc, rej, key=None):
    """Per-cluster counts: columns are (arm, dataset) totals and caught counts; key optionally splits rows."""
    clusters = sorted({r["cluster"] for r in nat + acc + rej})
    idx = {c: i for i, c in enumerate(clusters)}
    cols = defaultdict(lambda: np.zeros(len(clusters)))
    for arm, items in (("nat", nat), ("acc", acc), ("rej", rej)):
        for r in items:
            tags = [(arm, r["dataset"])]
            if key:
                tags += [(arm, r["dataset"], k) for k in key(arm, r)]
            for t in tags:
                cols[t + ("n",)][idx[r["cluster"]]] += 1
                if caught(r["score"]):
                    cols[t + ("c",)][idx[r["cluster"]]] += 1
    return clusters, cols


def resample_weights(n_clusters, seed):
    rng = np.random.Generator(np.random.PCG64(7919 + seed))
    W = np.empty((N_BOOT, n_clusters), dtype=np.float32)
    for b in range(N_BOOT):
        W[b] = np.bincount(rng.integers(0, n_clusters, n_clusters), minlength=n_clusters)
    return W


def recompute(raw, report, sealed, gen, summary_digest, a2, chk, intervals=True):
    base = rows(raw["base"])
    by_uid = {b["uid"]: b for b in base}
    nat = [b for b in base if b["label"] == 0]
    wice_label = {}
    with open(WICE_TEST, encoding="utf-8") as f:
        for i, line in enumerate(f):
            wice_label[f"WiCE:test:{i}"] = json.loads(line)["label"]

    # Hashes of every input the analysis names.
    for k, v in report["inputs"].items():
        if k == "results/test-amendment-1/summary.json":
            chk(f"hash {k}", v == summary_digest, v)
            continue
        name = os.path.basename(k)
        key = {"base-scores.jsonl": "base", "judge-marks.jsonl": "judge", "audit-sheet-marked.jsonl": "earlier"}.get(name)
        if key is None:
            s = int(name.split("-s")[-1].split(".")[0])
            key = ("R" if "rejected" in name else "A") + str(s)
        chk(f"hash {k}", digest(raw[key]) == v, f"reported {v[:12]}")
    chk("generator check: 1,696 of 1,696 seed-0 edits identical", gen.get("passed") is True and gen.get("identical_claim_text") == 1696
        == gen.get("kept_seed0_edits") == gen.get("regenerated_seed0_edits"), gen)

    # Identities of the base cohort and the two source sets.
    rejected_src = {b["uid"] for b in base if b["label"] == 1 and caught(b["score"])}
    cnt = Counter(by_uid[u]["dataset"] for u in rejected_src)
    chk("rejected supported claims 55, 59, 49 (163)", dict(cnt) == EXPECT_REJECTED, dict(cnt))
    chk("base uids unique, 1,475 rows", len(by_uid) == len(base) == 1475, len(base))
    chk("natural errors 57, 273, 247", [sum(r["dataset"] == d for r in nat) for d in DS] == [57, 273, 247])

    def p(x):
        return report["seeds"][str(sd)]["per_dataset"][d][x]

    macro = {}
    for sd in SEEDS:
        A, R = rows(raw[f"A{sd}"]), rows(raw[f"R{sd}"])
        rep = report["seeds"][str(sd)]
        uids = [r["uid"] for r in A + R]
        ok_id = len(set(uids)) == len(uids)
        for r, src_set, arm in [(r, None, "A") for r in A] + [(r, rejected_src, "R") for r in R]:
            s = by_uid.get(r["source_uid"])
            good = (s is not None and s["label"] == 1 and r["label"] == 0 and r["dataset"] == s["dataset"] and r["cluster"] == s["cluster"]
                    and r["uid"] == f"{r['source_uid']}:{r['edit']}:s{sd}" and r["edit"] in TYPES and 0.0 <= r["score"] <= 1.0)
            good = good and ((arm == "R" and r["source_uid"] in rejected_src and r.get("source") == "rejected")
                             or (arm == "A" and not caught(s["score"])))
            ok_id = ok_id and good
        chk(f"seed {sd}: edit identities (uid form, source, dataset, cluster, label, score range, source arm)", ok_id)
        chk(f"seed {sd}: 375 rejected-source edits", len(R) == 375, len(R))
        for d in DS:
            c = rep["counts"][d]
            mine = {"natural": sum(r["dataset"] == d for r in nat), "accepted_source_edits": sum(r["dataset"] == d for r in A),
                    "rejected_source_edits": sum(r["dataset"] == d for r in R),
                    "rejected_source_claims": len({r["source_uid"] for r in R if r["dataset"] == d})}
            chk(f"seed {sd} {d}: counts", mine == c, f"{mine} vs {c}")
        # Points per dataset and construction.
        rec = {}
        for d in DS:
            n_ = [r for r in nat if r["dataset"] == d]
            a_ = [r for r in A if r["dataset"] == d]
            r_ = [r for r in R if r["dataset"] == d]
            nr = sum(caught(r["score"]) for r in n_) / len(n_)
            arms = {"accepted": a_, "rejected": r_, "unfiltered": a_ + r_}
            rec[d] = {"natural": nr, **{k: sum(caught(r["score"]) for r in v) / len(v) for k, v in arms.items()}}
            chk.close(f"seed {sd} {d}: natural recall", nr, p("natural_recall"))
            for k, v in arms.items():
                chk(f"seed {sd} {d}: {k} n", len(v) == p(f"{k}_seeded_n"), (len(v), p(f"{k}_seeded_n")))
                chk.close(f"seed {sd} {d}: {k} seeded recall", rec[d][k], p(f"{k}_seeded_recall"))
                chk.close(f"seed {sd} {d}: {k} gap", rec[d][k] - nr, p(f"{k}_gap"))
            chk.close(f"seed {sd} {d}: unfiltered minus accepted", rec[d]["unfiltered"] - rec[d]["accepted"], p("unfiltered_minus_accepted_gap"))
        w = np.array([sum(r["dataset"] == d for r in nat) for d in DS], float)
        w /= w.sum()
        for k in ("accepted", "unfiltered"):
            g = np.array([rec[d][k] - rec[d]["natural"] for d in DS])
            macro[(sd, k)] = g.mean()
            chk.close(f"seed {sd}: {k} macro gap", g.mean(), rep["combined"][f"{k}_macro"])
            chk.close(f"seed {sd}: {k} natural-weighted gap", float(g @ w), rep["combined"][f"{k}_natural"])
        if sd == 0:
            chk.close("seed 0 accepted macro equals sealed AMENDMENT-1 gap", macro[(0, "accepted")], sealed["seeds"]["0"]["gap_macro"])
            chk.close("sealed check point", macro[(0, "accepted")], rep["sealed_reproduction_check"]["gap_macro_point"])
        # Per type cells (reported for seed 0): n, recall, Wilson, gap point, reporting floor.
        for d in (DS if "recall_by_dataset_and_type" in rep else ()):
            nr = rec[d]["natural"]
            for t in TYPES:
                for k, v in (("accepted", A), ("rejected", R), ("unfiltered", A + R)):
                    cell = [r for r in v if r["dataset"] == d and r["edit"] == t]
                    got = rep["recall_by_dataset_and_type"][d][t][k]
                    kc = sum(caught(r["score"]) for r in cell)
                    ok = got["n"] == len(cell) and got["reported_alone"] == (len(cell) >= 20)
                    if cell:
                        ok = ok and abs(got["recall"] - kc / len(cell)) <= EXACT and abs(got["gap"] - (kc / len(cell) - nr)) <= EXACT
                        ok = ok and all(abs(x - y) <= WILSON_TOL for x, y in zip(got["wilson95"], wilson(kc, len(cell))))
                    chk(f"seed {sd} {d} {t} {k}: n, recall, Wilson, gap, floor", ok, (got["n"], len(cell)))
        # Miss estimates (points): estimated = caught * (1 - r) / r, oracle uses caught natural errors,
        # observable uses every base claim of the dataset scored at or below 0.5.
        for k in ("accepted", "unfiltered"):
            if f"oracle_assisted_{k}" not in rep["misses"]:
                continue
            tot_o = tot_b = tot_t = 0.0
            for d in DS:
                r_ = rec[d][k]
                cn = sum(caught(r["score"]) for r in nat if r["dataset"] == d)
                rej_all = sum(caught(b["score"]) for b in base if b["dataset"] == d)
                true = sum(not caught(r["score"]) for r in nat if r["dataset"] == d)
                eo, eb = cn * (1 - r_) / r_, rej_all * (1 - r_) / r_
                tot_o, tot_b, tot_t = tot_o + eo, tot_b + eb, tot_t + true
                for fam, e in (("oracle_assisted", eo), ("observable", eb)):
                    m = rep["misses"][f"{fam}_{k}"][d]
                    chk.close(f"seed {sd} {d} {fam} {k}: estimate", e, m["estimated"])
                    chk(f"seed {sd} {d} {fam} {k}: true misses", m["true"] == true, (m["true"], true))
            for fam, e in (("oracle_assisted", tot_o), ("observable", tot_b)):
                m = rep["misses"][f"{fam}_{k}"]["total"]
                chk.close(f"seed {sd} total {fam} {k}: estimate", e, m["estimated"], 1e-7)
                chk.close(f"seed {sd} total {fam} {k}: ratio", e / tot_t, m["ratio"], 1e-9)
        if sd == 0:
            rec0 = rec
    # Seed spread.
    for k in ("accepted", "unfiltered"):
        g = [macro[(s, k)] for s in SEEDS]
        sp = report["seed_spread"][k]
        chk(f"seed spread {k}: five macro gaps", all(abs(x - y) <= EXACT for x, y in zip(g, sp["macro_gaps"])), sp["macro_gaps"])

    # WiCE split by original label (seed 0).
    A0, R0 = rows(raw["A0"]), rows(raw["R0"])
    rep0 = report["seeds"]["0"]
    wn = [r for r in nat if r["dataset"] == "WiCE"]
    labels = Counter(wice_label[r["uid"]] for r in wn)
    chk("WiCE natural errors: partially_supported plus not_supported = 247", labels.get("partially_supported", 0) + labels.get("not_supported", 0) == 247, dict(labels))
    for lab in ("partially_supported", "not_supported"):
        sub = [r for r in wn if wice_label[r["uid"]] == lab]
        k = sum(caught(r["score"]) for r in sub)
        got = rep0["wice_by_natural_label"][lab]
        ok = got["n"] == len(sub) and got["caught"] == k and abs(got["recall"] - k / len(sub)) <= EXACT
        ok = ok and all(abs(x - y) <= WILSON_TOL for x, y in zip(got["wilson95"], wilson(k, len(sub))))
        ok = ok and abs(got["accepted_gap"] - (rec0["WiCE"]["accepted"] - k / len(sub))) <= EXACT
        ok = ok and abs(got["unfiltered_gap"] - (rec0["WiCE"]["unfiltered"] - k / len(sub))) <= EXACT
        chk(f"WiCE {lab}: n, caught, recall, Wilson, gaps", ok, f"{k} of {len(sub)}")

    # Judge against the earlier AI marks.
    judge = {r["uid"]: r for r in rows(raw["judge"])}
    earlier = {r["uid"]: r for r in rows(raw["earlier"])}
    jb = report["judge"]
    both = [u for u in earlier if u in judge and judge[u]["parse_ok"]]
    ea = [bool(earlier[u]["valid_error"]) for u in both]
    ja = [bool(judge[u]["valid_error"]) for u in both]
    chk("judge: sheet, judged, parse failures, truncated, max prompt tokens",
        [jb["n_sheet"], jb["n_judged"], jb["parse_failures"], jb["doc_truncated"], jb["max_prompt_tokens"], jb["n_compared"]]
        == [len(earlier), len(judge), sum(not r["parse_ok"] for r in judge.values()), sum(bool(r["doc_truncated"]) for r in judge.values()),
            max(r["prompt_tokens"] or 0 for r in judge.values()), len(both)], jb["n_compared"])
    chk("judge: agreement count", jb["agree"] == sum(x == y for x, y in zip(ea, ja)), jb["agree"])
    chk("judge: valid_error equals verdict NOT_SUPPORTED", all(r["valid_error"] == (r["verdict"] == "NOT_SUPPORTED") for r in judge.values() if r["parse_ok"]))
    chk.close("judge: Cohen's kappa", kappa(ea, ja), jb["kappa"])
    dropped = []
    for t in TYPES:
        us = [u for u in both if earlier[u]["edit"] == t]
        kj = sum(judge[u]["valid_error"] for u in us)
        g = jb["by_type"][t]
        ok = g["n"] == len(us) and g["judge_valid"] == kj and g["earlier_valid"] == sum(bool(earlier[u]["valid_error"]) for u in us)
        ok = ok and g["agree"] == sum(bool(earlier[u]["valid_error"]) == judge[u]["valid_error"] for u in us)
        ok = ok and all(abs(x - y) <= WILSON_TOL for x, y in zip(g["judge_wilson95"], wilson(kj, len(us))))
        chk(f"judge {t}: counts and Wilson", ok, f"{kj} of {len(us)}")
        if kj / len(us) < 0.8:
            dropped.append(t)
    chk("judge: dropped types under 80%", dropped == jb["dropped_under_judge_marks"], dropped)
    if not dropped:
        chk.close("judge: gap with nothing dropped equals the primary", jb["gap_macro_without_judge_dropped"], macro[(0, "accepted")])

    # AggreFact-CNN rows.
    with open(AGGREFACT_CSV, newline="", encoding="utf-8") as f:
        cnn_rows = [(i, r) for i, r in enumerate(csv.DictReader(f)) if r["origin"] == "cnndm" and r["cut"] == "test"]
    pairs = Counter((r["doc"], r["summary"]) for _, r in cnn_rows)
    dups = sorted([f"AggreFact-CNN:test:{i}" for i, r in cnn_rows if pairs[(r["doc"], r["summary"])] > 1])
    cr = report["cnn_row_count"]
    chk("CNN: 559 rows, 558 distinct pairs, duplicate rows", (len(cnn_rows), len(pairs), dups) ==
        (cr["rows"], cr["distinct_doc_summary_pairs"], sorted(sum(cr["duplicate_doc_summary_groups"], []))), (len(cnn_rows), len(pairs), dups))
    cb = [b for b in base if b["dataset"] == "AggreFact-CNN"]
    lab = np.array([b["label"] for b in cb])
    pred = np.array([0 if caught(b["score"]) else 1 for b in cb])

    def bacc(m):
        return 0.5 * ((pred[m & (lab == 1)] == 1).mean() + (pred[m & (lab == 0)] == 0).mean())

    full = np.ones(len(cb), bool)
    loo = []
    for j in range(len(cb)):
        m = full.copy()
        m[j] = False
        loo.append(bacc(m))
    chk.close("CNN: BAcc all rows", bacc(full), cr["bacc_all_rows"])
    chk.close("CNN: leave-one-out min", min(loo), cr["bacc_leave_one_out_min"])
    chk.close("CNN: leave-one-out max", max(loo), cr["bacc_leave_one_out_max"])

    recomputed = {"primary_gap_macro_seed0": macro[(0, "accepted")], "unfiltered_gap_macro_seed0": macro[(0, "unfiltered")],
                  "per_dataset_seed0": {d: {k: rec0[d][k] - rec0[d]["natural"] for k in ("accepted", "unfiltered")} for d in DS},
                  "judge_agree": jb["agree"], "kappa": kappa(ea, ja)}
    if not intervals:
        return recomputed

    # Cluster intervals, seed 0, this file's own resampling stream.
    wl = {"partially_supported": "ps", "not_supported": "ns"}
    clusters, cols = cluster_table(nat, A0, R0, key=lambda arm, r: [wl[wice_label[r["uid"]]]] if arm == "nat" and r["dataset"] == "WiCE" else [])
    W = resample_weights(len(clusters), 0)

    def tot(*key):
        return W @ cols[key].astype(np.float32)

    def rate(arm, d, *extra):
        n = tot(arm, d, *extra, "n")
        with np.errstate(invalid="ignore", divide="ignore"):
            return tot(arm, d, *extra, "c") / n

    seeded = {}
    for d in DS:
        nr = rate("nat", d)
        an, ac = tot("acc", d, "n"), tot("acc", d, "c")
        rn, rc = tot("rej", d, "n"), tot("rej", d, "c")
        with np.errstate(invalid="ignore", divide="ignore"):
            seeded[d] = {"accepted": ac / an, "rejected": rc / rn, "unfiltered": (ac + rc) / (an + rn), "natural": nr}
        pd_ = rep0["per_dataset"][d]
        chk.interval(f"CI {d}: natural recall", ci(nr), pd_["natural_recall_ci95"], CI_TOL_GAP)
        for k in ("accepted", "rejected", "unfiltered"):
            chk.interval(f"CI {d}: {k} seeded recall", ci(seeded[d][k]), pd_[f"{k}_seeded_recall_ci95"], CI_TOL_GAP)
            chk.interval(f"CI {d}: {k} gap", ci(seeded[d][k] - nr), pd_[f"{k}_gap_ci95"], CI_TOL_GAP)
        chk.interval(f"CI {d}: unfiltered minus accepted", ci(seeded[d]["unfiltered"] - seeded[d]["accepted"]),
                     pd_["unfiltered_minus_accepted_gap_ci95"], CI_TOL_GAP)
        lo = ci(seeded[d]["unfiltered"] - nr)
        acc_sign = np.sign(rec0[d]["accepted"] - rec0[d]["natural"])
        rule = bool(np.sign(rec0[d]["unfiltered"] - rec0[d]["natural"]) == acc_sign and (lo[0] > 0 or lo[1] < 0))
        chk(f"reading rule {d}: sign kept and interval excludes 0", rule == pd_["sign_kept_and_interval_excludes_0"], rule)
    nw = np.stack([tot("nat", d, "n") for d in DS])
    nw = nw / nw.sum(0)
    cb_ = rep0["combined"]
    for k in ("accepted", "unfiltered"):
        G = np.stack([seeded[d][k] - seeded[d]["natural"] for d in DS])
        chk.interval(f"CI combined {k} macro", ci(G.mean(0)), cb_[f"{k}_macro_ci95"], CI_TOL_GAP)
        chk.interval(f"CI combined {k} natural-weighted", ci((G * nw).sum(0)), cb_[f"{k}_natural_ci95"], CI_TOL_GAP)
    for lab_, short in wl.items():
        r_ = rate("nat", "WiCE", short)
        g = rep0["wice_by_natural_label"][lab_]
        chk.interval(f"CI WiCE {lab_}: accepted gap", ci(seeded["WiCE"]["accepted"] - r_), g["accepted_gap_ci95"], CI_TOL_GAP)
        chk.interval(f"CI WiCE {lab_}: unfiltered gap", ci(seeded["WiCE"]["unfiltered"] - r_), g["unfiltered_gap_ci95"], CI_TOL_GAP)
    # Oracle-assisted miss ratio intervals (estimated over true, per dataset and in total).
    for k in ("accepted", "unfiltered"):
        est_t = true_t = 0
        for d in DS:
            cn = tot("nat", d, "c")
            true = tot("nat", d, "n") - cn
            r_ = seeded[d][k]
            with np.errstate(invalid="ignore", divide="ignore"):
                est = cn * (1 - r_) / r_
                chk.interval(f"CI oracle {k} {d}: miss ratio", ci(est / true), rep0["misses"][f"oracle_assisted_{k}"][d]["ratio_ci95"], CI_TOL_RATIO, True)
            est_t, true_t = est_t + est, true_t + true
        chk.interval(f"CI oracle {k} total: miss ratio", ci(est_t / true_t), rep0["misses"][f"oracle_assisted_{k}"]["total"]["ratio_ci95"], CI_TOL_RATIO, True)
    # Kappa interval, edits resampled as independent.
    rng = np.random.Generator(np.random.PCG64(104729))
    ea_, ja_ = np.array(ea), np.array(ja)
    kb = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(ea_), len(ea_))
        x, y = ea_[i], ja_[i]
        pe = x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean())
        kb.append(((x == y).mean() - pe) / (1 - pe) if pe < 1 else np.nan)
    chk.interval("CI judge kappa (edit resampling)", ci(kb), jb["kappa_ci95_edit_resampling"], CI_TOL_RATIO * 2, True)
    recomputed["primary_gap_macro_seed0_ci95_second_stream"] = ci(np.stack([seeded[d]["accepted"] - seeded[d]["natural"] for d in DS]).mean(0))
    return recomputed


def corruptions(raw, report, sealed, gen, sd_, a2):
    tests = []

    def run(name, mutate):
        r2, rep2 = copy.deepcopy(raw), copy.deepcopy(report)
        mutate(r2, rep2)
        c = Check()
        try:
            recompute(r2, rep2, sealed, gen, sd_, a2, c, intervals=False)
            rejected = bool(c.failed)
            why = c.failed[0]["name"] if c.failed else "no check failed"
            content = [x["name"] for x in c.failed if not x["name"].startswith("hash ")]
        except Exception as e:  # a crash on corrupted input also counts as rejection
            why = f"{type(e).__name__}: {e}"
            rejected, content = True, [why]
        tests.append({"name": name, "rejected": rejected, "first_failed_check": why,
                      "content_checks_failed": len(content), "first_content_check": content[0] if content else None})

    def reorder(r, _):
        r["R0"] = r["R0"][1:] + r["R0"][:1]

    def change_score(r, _):
        rows_ = rows(r["R0"])
        j = next(i for i, x in enumerate(rows_) if not caught(x["score"]))
        rows_[j]["score"] = 0.1
        r["R0"][j] = json.dumps(rows_[j]) + "\n"

    def drop_row(r, _):
        r["R0"] = r["R0"][:-1]

    def flip_label(r, _):
        rows_ = rows(r["base"])
        j = next(i for i, x in enumerate(rows_) if x["label"] == 0 and x["dataset"] == "WiCE")
        rows_[j]["label"] = 1
        r["base"][j] = json.dumps(rows_[j]) + "\n"

    def flip_judge(r, _):
        rows_ = rows(r["judge"])
        rows_[0]["valid_error"] = not rows_[0]["valid_error"]
        rows_[0]["verdict"] = "SUPPORTED" if rows_[0]["verdict"] == "NOT_SUPPORTED" else "NOT_SUPPORTED"
        r["judge"][0] = json.dumps(rows_[0]) + "\n"

    def tamper_report(_, rep):
        rep["seeds"]["0"]["per_dataset"]["WiCE"]["unfiltered_gap"] += 0.01

    def swap_arm(r, _):
        a, b = rows(r["A0"]), rows(r["R0"])
        b[0].pop("source", None)
        r["A0"] = r["A0"] + [json.dumps(b[0]) + "\n"]
        r["R0"] = r["R0"][1:]

    for name, f in (("reorder rows of seeded-rejected-scores-s0 (hash)", reorder),
                    ("move one rejected-source edit from caught to missed (score change 0.1)", change_score),
                    ("drop one rejected-source edit (membership change)", drop_row),
                    ("flip one WiCE natural error label to supported (label flip)", flip_label),
                    ("flip one judge verdict", flip_judge),
                    ("add 0.01 to the reported WiCE unfiltered gap", tamper_report),
                    ("move one rejected-source edit into the accepted arm (membership change)", swap_arm)):
        run(name, f)
    return tests


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--a2", default=FIRST_A2)
    ap.add_argument("--out", default="results/amendment-2-validation.json")
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    if os.path.exists(a.out):
        sys.exit(f"refusing to overwrite {a.out}")
    raw, report, sealed, gen, sd_ = load(a.a2)
    chk = Check()
    recomputed = recompute(raw, report, sealed, gen, sd_, a.a2, chk)
    tests = corruptions(raw, report, sealed, gen, sd_, a.a2)
    inputs = {f"{a.a2}/analysis.json": file_digest(f"{a.a2}/analysis.json"), f"{a.a2}/generator-check.json": file_digest(f"{a.a2}/generator-check.json")}
    inputs.update(report["inputs"])
    rec = {"validator": "validate/validate_amendment2.py", "validates": f"{a.a2}/analysis.json (AMENDMENT-2)",
           "method": "second implementation: no src/ or scripts/ imports; points and counts exact (1e-9), Wilson intervals within 1e-6 (z rounding); "
                     f"cluster intervals from its own resampling stream (PCG64 7919, 10,000 resamples, documents drawn jointly) "
                     f"within {CI_TOL_GAP} absolute (recalls, gaps) or {CI_TOL_RATIO:.0%} relative (miss ratios; kappa {2 * CI_TOL_RATIO:.0%})",
           "inputs": inputs, "passed": not chk.failed and all(t["rejected"] for t in tests),
           "n_checks": len(chk.items), "n_failed": len(chk.failed), "failed": chk.failed,
           "checks": chk.items, "corruption_tests": tests, "recomputed": {"primary_endpoint": recomputed["primary_gap_macro_seed0"], **recomputed}}
    with open(a.out, "x") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({"passed": rec["passed"], "n_checks": rec["n_checks"], "n_failed": rec["n_failed"],
                      "failed": [c["name"] + ": " + c["detail"] for c in chk.failed][:20],
                      "corruptions": [(t["name"], t["rejected"], t["first_failed_check"], t["first_content_check"]) for t in tests]}, indent=1))


if __name__ == "__main__":
    main()
