"""Second implementation for AMENDMENT-6 (results/test-amendment-6/analysis.json).

Written from AMENDMENT-6.md, AMENDMENT-4.md, AMENDMENT-3.md, PROTOCOL.md and the raw score files. It imports
nothing from src/ or scripts/; it reuses helpers of validate/validate_amendment4.py (validator code: Check,
within, verdict, pct, sha). Its own estimators:
- AUROC by cumulative weight sums over the sorted supported scores (P(error < supported) + half the ties),
  with cluster multiplicities as weights inside each resample;
- matched-specificity threshold as the k-th lowest supported score of the (resampled) multiset,
  k = floor(q times the supported count), recall as the share of errors at or below it;
- recalls at 0.5 by counting (a claim is caught when its score is at or below 0.5).
Intervals: the stream AMENDMENT-6.md names (default_rng([6, seed, dataset]) for Part A and
default_rng([6, 100 + seed, dataset]) for Part B, integers(0, K, K) per resample over the sorted cluster ids of
the dataset's rows and edits) must give the reported endpoints exactly; an own stream (PCG64 60607 + 10 seed +
dataset) must land within 0.03. Dataset-level gaps at 0.5 (items 4, 5) are checked on points exactly and on
intervals by an own cluster stream (within 0.02, single types 0.03), since their stream is the sealed AMENDMENT-2
one. Within-document gaps (items 6, 7) use the AMENDMENT-4 key and must match exactly.
Planted corruptions (each must be rejected): row reorder, one supported score changed, one edit dropped
(membership), one label flipped, one reported interval endpoint changed, one verdict changed, one overlap count
changed.

Usage: validate_amendment6.py [--a6 results/test-amendment-6] [--out results/amendment-6-validation.json]
                              [--no-own-stream]
"""
import argparse
import copy
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import validate_amendment4 as va4  # noqa: E402  (validator code, not producer code)

ROOT = va4.ROOT
SEEDS = (0, 1, 2, 3, 4)
DS_A = ("AggreFact-CNN", "AggreFact-XSum", "WiCE")
DS_B = ("AggreFact-CNN", "AggreFact-XSum")
TYPES = ("number", "date", "entity", "negation")
QS = (0.10, 0.25)
QKEY = {0.10: "0.10", 0.25: "0.25"}
N_BOOT = 10000
T = 0.5
FLOOR_TYPE = 20
EXACT = 1e-9
CI_TOL_OWN = 0.03
CI_TOL_DL = 0.02
CI_TOL_TYPE = 0.03
CHUNK = 1000
SEALS = va4.SEALS + ("results/freeze-amendment-5.json", "results/freeze-amendment-6.json")
INPUTS = (["results/test/base-scores.jsonl", "results/test-amendment-2/analysis.json",
           "results/test-amendment-3/analysis.json", "results/test-amendment-5-analysis/analysis.json",
           "results/test-amendment-5/cohort.jsonl", "results/test-amendment-5/base-scores.jsonl"]
          + [f"results/test/seeded-scores-s{s}.jsonl" for s in SEEDS]
          + [f"results/test-amendment-5/seeded-scores-s{s}.jsonl" for s in SEEDS])
SIGN_VERDICT = ("survives with the same sign", "reverses", "interval includes 0")


def caught(x):
    return x <= T



class Arms:
    """One dataset: supported scores, error arms, cluster index per row, and the sorted cluster list."""

    def __init__(self, sup, arms, clusters):
        self.K = len(clusters)
        ix = {c: i for i, c in enumerate(clusters)}
        o = np.argsort([r["score"] for r in sup], kind="stable")
        self.s = np.array([sup[i]["score"] for i in o], float)
        self.sc = np.array([ix[sup[i]["cluster"]] for i in o], int)
        self.arms = {}
        for name, rows in arms.items():
            oe = np.argsort([r["score"] for r in rows], kind="stable")
            e = np.array([rows[i]["score"] for i in oe], float)
            ec = np.array([ix[rows[i]["cluster"]] for i in oe], int)
            self.arms[name] = (e, ec, np.searchsorted(self.s, e, "left"), np.searchsorted(self.s, e, "right"))

    def stats(self, C):
        """C: (B, K) cluster multiplicities. Returns per arm AUROC and recall at matched rejection, per q."""
        Ws = C[:, self.sc]
        cum = np.concatenate([np.zeros((len(C), 1)), np.cumsum(Ws, 1)], 1)
        tot = cum[:, -1]
        out = {}
        thr = {}
        for q in QS:
            k = np.floor(q * tot)
            j = (cum[:, 1:] < k[:, None]).sum(1)
            j = np.minimum(j, len(self.s) - 1)
            t = self.s[j]
            rej = np.take_along_axis(cum, np.searchsorted(self.s, t, "right")[:, None], 1)[:, 0]
            thr[q] = (t, k, rej, tot)
        for name, (e, ec, lt, le) in self.arms.items():
            We = C[:, ec]
            totE = We.sum(1)
            greater = tot[:, None] - cum[:, le]
            ties = cum[:, le] - cum[:, lt]
            auc = (We * (greater + 0.5 * ties)).sum(1) / (tot * totE)
            cumE = np.concatenate([np.zeros((len(C), 1)), np.cumsum(We, 1)], 1)
            rec = {}
            for q in QS:
                t = thr[q][0]
                pos = np.searchsorted(e, t, "right")
                rec[q] = np.take_along_axis(cumE, pos[:, None], 1)[:, 0] / totE
            out[name] = (auc, rec)
        return out, thr

    def boot(self, draw):
        res = {n: ([], {q: [] for q in QS}) for n in self.arms}
        for b0 in range(0, N_BOOT, CHUNK):
            C = np.stack([np.bincount(draw(), minlength=self.K) for _ in range(min(CHUNK, N_BOOT - b0))]).astype(float)
            o, _ = self.stats(C)
            for n, (auc, rec) in o.items():
                res[n][0].append(auc)
                for q in QS:
                    res[n][1][q].append(rec[q])
        return {n: (np.concatenate(a), {q: np.concatenate(r[q]) for q in QS}) for n, (a, r) in res.items()}


def sign_verdict(point, ci, ref):
    lo, hi = ci
    if not (lo > 0 or hi < 0):
        return SIGN_VERDICT[2]
    return SIGN_VERDICT[0] if np.sign(point) == np.sign(ref) else SIGN_VERDICT[1]


def threshold_free(sup, nat, sed, clusters, key, own_rng, ref=None):
    """Items 1, 2 (Part A) and 8 (Part B) for one dataset and seed. Returns record and resample arrays."""
    A = Arms(sup, {"natural": nat, "seeded": sed}, clusters)
    pt, thr = A.stats(np.ones((1, A.K)))
    r = {"documents": A.K, "supported": len(sup), "natural_errors": len(nat), "seeded_edits": len(sed)}
    if ref is not None:
        r["reference_gap_at_0.5"] = ref
    rng = np.random.default_rng(key)
    bs = A.boot(lambda: rng.integers(0, A.K, A.K))
    own = A.boot(lambda: own_rng.integers(0, A.K, A.K)) if own_rng is not None else None
    for arm in ("natural", "seeded"):
        r[f"auroc_{arm}"] = float(pt[arm][0][0])
        r[f"auroc_{arm}_ci95"] = va4.pct(bs[arm][0])
    r["auroc_gap"] = r["auroc_seeded"] - r["auroc_natural"]
    r["auroc_gap_ci95"] = va4.pct(bs["seeded"][0] - bs["natural"][0])
    rej05 = sum(caught(x["score"]) for x in sup)
    nr = sum(caught(x["score"]) for x in nat) / len(nat)
    sr = sum(caught(x["score"]) for x in sed) / len(sed)
    r["at_threshold_0.5"] = {"supported_rejected": rej05, "supported_rejection_rate": rej05 / len(sup),
                             "natural_recall": nr, "seeded_recall": sr, "gap": sr - nr}
    r["matched_specificity"] = {}
    for q in QS:
        t, k, rej, tot = thr[q]
        m = {"threshold": float(t[0]), "supported_rejected": int(rej[0]), "realised_rejection_rate": float(rej[0] / tot[0]),
             "_k": int(k[0])}
        for arm in ("natural", "seeded"):
            m[f"{arm}_recall"] = float(pt[arm][1][q][0])
            m[f"{arm}_recall_ci95"] = va4.pct(bs[arm][1][q])
        m["gap"] = m["seeded_recall"] - m["natural_recall"]
        m["gap_ci95"] = va4.pct(bs["seeded"][1][q] - bs["natural"][1][q])
        if ref is not None:
            m["verdict"] = sign_verdict(m["gap"], m["gap_ci95"], ref)
        r["matched_specificity"][QKEY[q]] = m
    if ref is not None:
        r["auroc_gap_verdict"] = sign_verdict(r["auroc_gap"], r["auroc_gap_ci95"], ref)
    ownci = None
    if own is not None:
        ownci = {"auroc_natural_ci95": va4.pct(own["natural"][0]), "auroc_seeded_ci95": va4.pct(own["seeded"][0]),
                 "auroc_gap_ci95": va4.pct(own["seeded"][0] - own["natural"][0])}
        for q in QS:
            ownci[f"{QKEY[q]}|gap_ci95"] = va4.pct(own["seeded"][1][q] - own["natural"][1][q])
    arrays = {"auroc_natural": bs["natural"][0], "auroc_seeded": bs["seeded"][0],
              "auroc_gap": bs["seeded"][0] - bs["natural"][0],
              "natural_recall_q0.10": bs["natural"][1][0.10]}
    for q in QS:
        arrays[f"q{q}|gap"] = bs["seeded"][1][q] - bs["natural"][1][q]
    return r, arrays, ownci


def cluster_weights(clusters, rng):
    K = len(clusters)
    W = np.empty((N_BOOT, K), np.float64)
    for b in range(N_BOOT):
        W[b] = np.bincount(rng.integers(0, K, K), minlength=K)
    return W


def col(rows, ix, K):
    n, c = np.zeros(K), np.zeros(K)
    for r in rows:
        n[ix[r["cluster"]]] += 1
        c[ix[r["cluster"]]] += caught(r["score"])
    return n, c


def dl_gap(nat, sed, ix, W):
    nn, nc = col(nat, ix, len(ix))
    en, ec = col(sed, ix, len(ix))
    out = {"seeded_n": int(en.sum()), "natural_recall": nc.sum() / nn.sum(),
           "seeded_recall": (ec.sum() / en.sum()) if en.sum() else None}
    out["gap"] = None if out["seeded_recall"] is None else out["seeded_recall"] - out["natural_recall"]
    arr = None
    if W is not None and en.sum():
        with np.errstate(all="ignore"):
            arr = (W @ ec) / (W @ en) - (W @ nc) / (W @ nn)
        arr = arr[np.isfinite(arr)]
    return out, arr



def compare(chk, lab, got, want, ci_tol=EXACT):
    """Every key of got (skipping keys that start with _) against want."""
    if not isinstance(want, dict):
        chk(f"{lab} present", False, f"reported {want}")
        return
    for k, v in got.items():
        if k.startswith("_"):
            continue
        w = want.get(k)
        if isinstance(v, dict):
            compare(chk, f"{lab} {k}", v, w, ci_tol)
        elif isinstance(v, list):
            chk.interval(f"{lab} {k}", v, w if w is not None else [9, 9], ci_tol)
        elif isinstance(v, (bool, str)) or v is None:
            chk(f"{lab} {k}", w == v, f"got {v} reported {w}")
        elif isinstance(v, (int, np.integer)) and not isinstance(v, bool) and isinstance(w, int):
            chk(f"{lab} {k}", w == v, f"got {v} reported {w}")
        else:
            chk.close(f"{lab} {k}", v, w)


def uncovered(got, want, path=""):
    """Report keys not recomputed (numbers or lists), to show nothing is passed through unchecked."""
    miss = []
    if isinstance(want, dict):
        for k, w in want.items():
            if k not in got:
                miss.append(f"{path}/{k}")
            elif isinstance(w, dict) and isinstance(got.get(k), dict):
                miss += uncovered(got[k], w, f"{path}/{k}")
    return miss



def load(a6):
    raw = {p: open(os.path.join(ROOT, p)).read() for p in INPUTS}
    raw["_report"] = open(os.path.join(ROOT, a6, "analysis.json")).read()
    raw["_progress"] = open(os.path.join(ROOT, a6, "progress.jsonl")).read()
    return raw


def recompute(raw, chk, intervals=True, own=True):
    jl = va4.jl
    report = json.loads(raw["_report"])
    prog = jl(raw["_progress"])
    a3 = json.loads(raw["results/test-amendment-3/analysis.json"])
    a5 = json.loads(raw["results/test-amendment-5-analysis/analysis.json"])
    rec = {"part_a": {}, "part_b": {}}

    # seals, inputs, settings
    for sp in SEALS:
        seal = json.load(open(os.path.join(ROOT, sp)))
        for p, h in seal["files"].items():
            chk(f"seal {sp} {p}", va4.file_sha(os.path.join(ROOT, p)) == h, "", kind="hash")
    rin = report.get("inputs", {})
    for p in INPUTS:
        chk(f"input sha256 {p}", va4.sha(raw[p]) == rin.get(p), "", kind="hash")
    chk("report lists no other input", set(rin) == set(INPUTS), sorted(set(rin) ^ set(INPUTS)), kind="hash")
    chk("progress input hashes equal report inputs", bool(prog) and prog[0].get("sha256") == rin, "", kind="hash")
    stages = [x.get("stage") for x in prog]
    want_st = ["inputs"] + [f"part-a-seed-{s}" for s in SEEDS] + [f"part-b-seed-{s}" for s in SEEDS] + ["done"]
    chk("progress stages in order and done", stages == want_st, stages)
    chk("n_boot", report.get("n_boot") == N_BOOT, report.get("n_boot"))
    chk("threshold", report.get("threshold") == T, report.get("threshold"))
    chk("matched_rejection_rates", report.get("matched_rejection_rates") == list(QS), report.get("matched_rejection_rates"))
    chk("type_floor", report.get("type_floor") == FLOOR_TYPE, report.get("type_floor"))

    # Part A identities
    base = jl(raw["results/test/base-scores.jsonl"])
    by = {r["uid"]: r for r in base}
    chk("SOTA base uids unique", len(by) == len(base), len(base))
    chk("SOTA base split, dataset prefix, labels, scores",
        all(":test:" in r["uid"] and r["uid"].split(":")[0] == r["dataset"] and r["label"] in (0, 1)
            and 0 <= r["score"] <= 1 for r in base))
    chk("SOTA base datasets", {r["dataset"] for r in base} == set(DS_A), sorted({r["dataset"] for r in base}))
    ds_of = defaultdict(set)
    for r in base:
        ds_of[r["cluster"]].add(r["dataset"])
    multi = sum(len(v) > 1 for v in ds_of.values())
    chk("clusters_in_more_than_one_dataset", report.get("clusters_in_more_than_one_dataset") == multi == 0, multi)
    seeds_a = {}
    for s in SEEDS:
        ed = jl(raw[f"results/test/seeded-scores-s{s}.jsonl"])
        ok = all(r["source_uid"] in by and by[r["source_uid"]]["label"] == 1 and not caught(by[r["source_uid"]]["score"])
                 and by[r["source_uid"]]["cluster"] == r["cluster"] and by[r["source_uid"]]["dataset"] == r["dataset"]
                 and r["label"] == 0 and r["edit"] in TYPES and r["uid"] == f'{r["source_uid"]}:{r["edit"]}:s{s}'
                 and 0 <= r["score"] <= 1 for r in ed)
        chk(f"A s{s} every edit has an accepted supported source in the same document", ok)
        chk(f"A s{s} edit uids unique", len({r["uid"] for r in ed}) == len(ed), len(ed))
        seeds_a[s] = ed

    # Part A, items 1 to 5
    stab = defaultdict(lambda: {"verdicts": [], "points": []})
    for s in SEEDS:
        rs = report.get("part_a", {}).get(str(s), {})
        ed = seeds_a[s]
        pd, arrs = {}, {}
        for di, d in enumerate(DS_A):
            rows = [r for r in base if r["dataset"] == d]
            sup = [r for r in rows if r["label"] == 1]
            nat = [r for r in rows if r["label"] == 0]
            sed = [r for r in ed if r["dataset"] == d]
            clusters = sorted({r["cluster"] for r in rows + sed})
            ref = (sum(caught(r["score"]) for r in sed) / len(sed)) - (sum(caught(r["score"]) for r in nat) / len(nat))
            own_rng = np.random.Generator(np.random.PCG64(60607 + 10 * s + di)) if (intervals and own) else None
            if intervals:
                r, ar, ownci = threshold_free(sup, nat, sed, clusters, [6, s, di], own_rng, ref)
            else:
                r, ar, ownci = threshold_free_points(sup, nat, sed, clusters, ref)
            rw = rs.get("per_dataset", {}).get(d, {})
            lab = f"A s{s} {d}"
            if not intervals:
                r = strip_ci(r)
            compare(chk, lab, r, rw)
            for q in QS:
                m = r["matched_specificity"][QKEY[q]]
                chk(f"{lab} q{q} k equals floor(q n)", m["_k"] == math.floor(q * len(sup)), m["_k"])
            if ownci:
                for k, v in ownci.items():
                    if "|" in k:
                        qk, f = k.split("|")
                        w = rw.get("matched_specificity", {}).get(qk, {}).get(f, [9, 9])
                    else:
                        w = rw.get(k, [9, 9])
                    chk.interval(f"{lab} {k} (own stream)", v, w, CI_TOL_OWN)
            chk.close(f"{lab} gap at 0.5 equals AMENDMENT-2 accepted_gap", r["at_threshold_0.5"]["gap"],
                      json.loads(raw["results/test-amendment-2/analysis.json"])["seeds"][str(s)]["per_dataset"][d]["accepted_gap"])
            if intervals:
                stab[f"{d}|auroc_gap"]["verdicts"].append(r["auroc_gap_verdict"])
                stab[f"{d}|auroc_gap"]["points"].append(r["auroc_gap"])
                for q in QS:
                    m = r["matched_specificity"][QKEY[q]]
                    stab[f"{d}|matched_{QKEY[q]}_gap"]["verdicts"].append(m["verdict"])
                    stab[f"{d}|matched_{QKEY[q]}_gap"]["points"].append(m["gap"])
            pd[d], arrs[d] = r, ar
        if intervals:  # points-only corruption runs carry no intervals or verdicts
            miss = uncovered(pd, rs.get("per_dataset", {}))
            chk(f"A s{s} per_dataset: every reported field recomputed", not miss, miss[:5])

        # item 3: macro and CNN minus WiCE
        mac = {}
        for k in ("auroc_natural", "auroc_seeded", "auroc_gap", "q0.1|gap", "q0.25|gap"):
            def pt(d, k=k):
                r = pd[d]
                if k.startswith("q"):
                    return r["matched_specificity"]["0.10" if k == "q0.1|gap" else "0.25"]["gap"]
                return r[k]
            mac[k] = {"point": float(np.mean([pt(d) for d in DS_A]))}
            if intervals:
                mac[k]["ci95"] = va4.pct(np.mean([arrs[d][k] for d in DS_A], 0))
        compare(chk, f"A s{s} macro", mac, rs.get("macro", {}))
        cmw = {}
        diffs = {"auroc_natural": ("auroc_natural", lambda d: pd[d]["auroc_natural"]),
                 "natural_recall_q0.10": ("natural_recall_q0.10", lambda d: pd[d]["matched_specificity"]["0.10"]["natural_recall"]),
                 "auroc_seeded": ("auroc_seeded", lambda d: pd[d]["auroc_seeded"]),
                 "auroc_gap": ("auroc_gap", lambda d: pd[d]["auroc_gap"])}
        nat05 = pd["AggreFact-CNN"]["at_threshold_0.5"]["natural_recall"] - pd["WiCE"]["at_threshold_0.5"]["natural_recall"]
        for k, (ak, f) in diffs.items():
            cmw[k] = {"point": f("AggreFact-CNN") - f("WiCE")}
            if intervals:
                cmw[k]["ci95"] = va4.pct(arrs["AggreFact-CNN"][ak] - arrs["WiCE"][ak])
                if k in ("auroc_natural", "natural_recall_q0.10"):
                    lo, hi = cmw[k]["ci95"]
                    holds = (lo > 0 or hi < 0) and np.sign(cmw[k]["point"]) == np.sign(nat05)
                    cmw[k]["_holds"] = bool(holds)
                    rv = rs.get("cnn_minus_wice", {}).get(k, {}).get("verdict")
                    chk(f"A s{s} cnn_minus_wice {k} verdict says the difference is shown only when it holds",
                        (rv == "interval includes 0") == (not holds) or (holds and rv not in (None, "interval includes 0")), rv)
        cmw["natural_recall_at_0.5_point"] = nat05
        compare(chk, f"A s{s} cnn_minus_wice", cmw, rs.get("cnn_minus_wice", {}))

        # items 4 and 5: dataset level at 0.5
        dl_rep = rs.get("dataset_level_0.5", {})
        nat_all = [r for r in base if r["label"] == 0]
        clusters_all = sorted({r["cluster"] for r in nat_all + ed})
        ix = {c: i for i, c in enumerate(clusters_all)}
        W = cluster_weights(clusters_all, np.random.Generator(np.random.PCG64(7927 + 1000 + s))) if (intervals and own) else None
        dlr = {}
        for name, keep in (("entity_excluded", lambda r: r["edit"] != "entity"),
                           ("negation_excluded", lambda r: r["edit"] != "negation")):
            dlr[name], arr_m = {}, []
            for d in DS_A:
                out, arr = dl_gap([r for r in nat_all if r["dataset"] == d],
                                  [r for r in ed if r["dataset"] == d and keep(r)], ix, W)
                dlr[name][d] = out
                rw = dl_rep.get(name, {}).get(d, {})
                compare(chk, f"A s{s} {name} {d}", out, rw)
                if arr is not None:
                    chk.interval(f"A s{s} {name} {d} gap_ci95 (own stream)", va4.pct(arr), rw.get("gap_ci95", [9, 9]), CI_TOL_DL)
                    arr_m.append(arr)
                if name == "entity_excluded":
                    a3d = a3["seeds"][str(s)]["dataset_level"]["entity_excluded"][d]
                    chk.close(f"A s{s} entity_excluded {d} gap equals AMENDMENT-3", out["gap"], a3d.get("gap"))
                    chk.interval(f"A s{s} entity_excluded {d} reported gap_ci95 equals AMENDMENT-3", rw.get("gap_ci95"),
                                 a3d.get("gap_ci95", [9, 9]), EXACT)
            mk = "macro_" + name
            m = float(np.mean([dlr[name][d]["gap"] for d in DS_A]))
            chk.close(f"A s{s} {mk}", m, dl_rep.get(mk, {}).get("macro"))
            if arr_m and all(len(a) == N_BOOT for a in arr_m):
                chk.interval(f"A s{s} {mk} ci95 (own stream)", va4.pct(np.mean(arr_m, 0)),
                             dl_rep.get(mk, {}).get("macro_ci95", [9, 9]), CI_TOL_DL)
            if name == "entity_excluded":
                a3m = a3["seeds"][str(s)]["dataset_level"]["macro_entity_excluded"]
                chk.close(f"A s{s} macro_entity_excluded equals AMENDMENT-3", m, a3m.get("macro"))
            dlr[mk] = m
        dlr["single_type"] = {}
        for t in TYPES:
            dlr["single_type"][t] = {}
            for d in DS_A:
                out, arr = dl_gap([r for r in nat_all if r["dataset"] == d],
                                  [r for r in ed if r["dataset"] == d and r["edit"] == t], ix, W)
                out["above_floor"] = out["seeded_n"] >= FLOOR_TYPE
                rw = dl_rep.get("single_type", {}).get(t, {}).get(d, {})
                compare(chk, f"A s{s} single {t} {d}", out, rw)
                if arr is not None and len(arr) > N_BOOT * 0.99:
                    chk.interval(f"A s{s} single {t} {d} gap_ci95 (own stream)", va4.pct(arr), rw.get("gap_ci95", [9, 9]),
                                 CI_TOL_TYPE)
                dlr["single_type"][t][d] = out
        rec["part_a"][str(s)] = {"per_dataset": {d: {k: v for k, v in pd[d].items() if not k.startswith("_")} for d in DS_A},
                                 "macro": mac, "cnn_minus_wice": cmw, "dataset_level_0.5": dlr}
    if intervals:
        for k, v in stab.items():
            rv = report.get("seed_stability_part_a", {}).get(k, {})
            chk(f"seed_stability_part_a {k} verdicts", rv.get("verdicts") == v["verdicts"], rv.get("verdicts"))
            chk(f"seed_stability_part_a {k} same_verdict_all_seeds",
                rv.get("same_verdict_all_seeds") == (len(set(v["verdicts"])) == 1))
            chk.close(f"seed_stability_part_a {k} min", min(v["points"]), rv.get("min"))
            chk.close(f"seed_stability_part_a {k} max", max(v["points"]), rv.get("max"))
        rec["seed_stability_part_a"] = {k: {"verdicts": v["verdicts"], "same_verdict_all_seeds": len(set(v["verdicts"])) == 1}
                                        for k, v in stab.items()}

    # Part B identities
    cohort = jl(raw["results/test-amendment-5/cohort.jsonl"])
    bb = jl(raw["results/test-amendment-5/base-scores.jsonl"])
    meta = {r["uid"]: r for r in cohort}
    bby = {r["uid"]: r for r in bb}
    chk("B base rows equal cohort rows", set(bby) == set(meta) and len(bb) == len(cohort), len(bb))
    chk("B base dataset, document and label equal cohort",
        all(all(bby[u][k] == meta[u][k] for k in ("dataset", "cluster", "label")) for u in bby if u in meta))
    labs = defaultdict(set)
    for r in cohort:
        labs[(r["dataset"], r["cluster"])].add(r["label"])
    chk("B every cohort document holds both gold labels", all(v == {0, 1} for v in labs.values()))
    sota_clusters = {d: {r["cluster"] for r in base if r["dataset"] == d} for d in DS_B}
    for s in SEEDS:
        rs = report.get("part_b", {}).get(str(s), {})
        ed = jl(raw[f"results/test-amendment-5/seeded-scores-s{s}.jsonl"])
        ok = all(r["source_uid"] in bby and bby[r["source_uid"]]["label"] == 1 and not caught(bby[r["source_uid"]]["score"])
                 and bby[r["source_uid"]]["cluster"] == r["cluster"] and r["dataset"] == bby[r["source_uid"]]["dataset"]
                 and r["label"] == 0 and r["edit"] in TYPES and r["uid"] == f'{r["source_uid"]}:{r["edit"]}:s{s}' for r in ed)
        chk(f"B s{s} every edit has an accepted supported source in the same document", ok)
        a5s = a5["seeds"][str(s)]
        a6ref_neg = rec["part_a"][str(s)]["dataset_level_0.5"]["negation_excluded"]
        wd, tf = {}, {}
        for j, d in enumerate(DS_B):
            rows = [r for r in bb if r["dataset"] == d]
            nat = [r for r in rows if r["label"] == 0]
            sup = [r for r in rows if r["label"] == 1]
            sed = [r for r in ed if r["dataset"] == d]
            ref0 = va4.within(nat, sed, [s, j, 0]) if intervals else None
            # item 6: pooled and document-weighted, AMENDMENT-4 key, all groups
            if intervals:
                out, spec, _ = ref0
                acc = {k: out[k] for k in ("overlap_documents", "natural_errors", "seeded_edits", "gap_doc_weighted",
                                           "gap_pooled", "natural_recall", "seeded_recall")}
                acc["gap_doc_weighted_ci95"], acc["gap_pooled_ci95"] = va4.pct(spec[0]), va4.pct(spec[1])
                acc["verdict"] = va4.verdict(out, acc["gap_doc_weighted_ci95"], rec_ref_gap(raw, s, d))
                k5 = a5s[d]["all_groups|accepted"]
                for f in ("gap_doc_weighted", "gap_pooled"):
                    chk.close(f"B s{s} {d} {f} equals AMENDMENT-5 analysis", acc[f], k5.get(f))
                    chk.interval(f"B s{s} {d} {f}_ci95 equals AMENDMENT-5 analysis", acc[f + "_ci95"], k5.get(f + "_ci95", [9, 9]), EXACT)
                # item 7: negation excluded
                neg = [r for r in sed if r["edit"] != "negation"]
                out7, spec7, _ = va4.within(nat, neg, [s, j, 0, 2])
                n7 = dict(out7)
                n7["gap_doc_weighted_ci95"], n7["gap_pooled_ci95"] = va4.pct(spec7[0]), va4.pct(spec7[1])
                n7["reference_sota_negation_excluded_gap"] = a6ref_neg[d]["gap"]
                n7["verdict"] = va4.verdict(out7, n7["gap_doc_weighted_ci95"], a6ref_neg[d]["gap"])
                k5x = a5s[d]["all_groups|accepted_entity_excluded"]
                ent = {f: k5x.get(f) for f in ("overlap_documents", "natural_errors", "seeded_edits", "gap_doc_weighted",
                                               "gap_doc_weighted_ci95", "gap_pooled", "gap_pooled_ci95", "verdict")}
                outx, specx, _ = va4.within(nat, [r for r in sed if r["edit"] != "entity"], [s, j, 0, 1])
                chk.close(f"B s{s} {d} entity-excluded recomputed equals AMENDMENT-5 analysis", outx["gap_doc_weighted"],
                          k5x.get("gap_doc_weighted"))
                chk.interval(f"B s{s} {d} entity-excluded ci95 recomputed equals AMENDMENT-5 analysis", va4.pct(specx[0]),
                             k5x.get("gap_doc_weighted_ci95", [9, 9]), EXACT)
                wd[d] = {"accepted": acc, "negation_excluded": n7, "entity_excluded_from_amendment5": ent}
                compare(chk, f"B s{s} within {d}", wd[d], rs.get("within_document", {}).get(d, {}))
            # item 8
            clusters = sorted({r["cluster"] for r in rows + sed})
            own_rng = np.random.Generator(np.random.PCG64(60607 + 1000 + 10 * s + j)) if (intervals and own) else None
            if intervals:
                r8, _, own8 = threshold_free(sup, nat, sed, clusters, [6, 100 + s, j], own_rng, None)
            else:
                r8, _, own8 = threshold_free_points(sup, nat, sed, clusters, None)
                r8 = strip_ci(r8)
            r8.pop("auroc_gap_verdict", None)
            rw = rs.get("threshold_free", {}).get(d, {})
            compare(chk, f"B s{s} threshold_free {d}", r8, rw)
            if own8:
                chk.interval(f"B s{s} threshold_free {d} auroc_gap_ci95 (own stream)", own8["auroc_gap_ci95"],
                             rw.get("auroc_gap_ci95", [9, 9]), CI_TOL_OWN)
            tf[d] = {k: v for k, v in r8.items() if not k.startswith("_")}
            # item 9 (seed 0)
            if s == 0:
                nis = [r for r in nat if meta[r["uid"]]["sota_uid"] is None]
                eis = [r for r in sed if meta[r["source_uid"]]["sota_uid"] is None]
                ov = {r["cluster"] for r in nis} & {r["cluster"] for r in eis}
                docs_with_sota_row = {r["cluster"] for r in cohort if r["dataset"] == d and r["sota_uid"] is not None}
                o9 = {"not_in_sota_file_overlap_documents": len(ov),
                      "of_which_hold_a_row_in_the_sota_test_file": len(ov & docs_with_sota_row),
                      "of_which_are_clusters_of_results_test_base_scores": len(ov & sota_clusters[d]),
                      "cohort_documents": len({r["cluster"] for r in rows}),
                      "cohort_documents_in_results_test_base_scores": len({r["cluster"] for r in rows} & sota_clusters[d])}
                compare(chk, f"B overlap {d}", o9, report.get("part_b_document_overlap_seed0", {}).get(d, {}))
                chk(f"B overlap {d} not_in_sota_file count equals AMENDMENT-5",
                    o9["not_in_sota_file_overlap_documents"] == a5["seeds"]["0"][d]["not_in_sota_file|accepted"]["overlap_documents"])
                rec.setdefault("part_b_document_overlap_seed0", {})[d] = o9
        rec["part_b"][str(s)] = {"within_document": wd, "threshold_free": tf}

    # producer's own checks block
    cks = report.get("checks", {})
    chk("report internal checks all 0.0 and checks_passed", report.get("checks_passed") is True and cks
        and all(v == 0.0 for v in cks.values()), cks)
    return rec


def rec_ref_gap(raw, s, d):
    a2 = json.loads(raw["results/test-amendment-2/analysis.json"])
    return a2["seeds"][str(s)]["per_dataset"][d]["accepted_gap"]


def strip_ci(r):
    if isinstance(r, dict):
        return {k: strip_ci(v) for k, v in r.items() if not k.endswith("_ci95") and not k.endswith("verdict")}
    return r


def threshold_free_points(sup, nat, sed, clusters, ref):
    """Points only (used by the corruption runs that skip intervals)."""
    A = Arms(sup, {"natural": nat, "seeded": sed}, clusters)
    pt, thr = A.stats(np.ones((1, A.K)))
    r = {"documents": A.K, "supported": len(sup), "natural_errors": len(nat), "seeded_edits": len(sed)}
    if ref is not None:
        r["reference_gap_at_0.5"] = ref
    for arm in ("natural", "seeded"):
        r[f"auroc_{arm}"] = float(pt[arm][0][0])
    r["auroc_gap"] = r["auroc_seeded"] - r["auroc_natural"]
    rej05 = sum(caught(x["score"]) for x in sup)
    nr = sum(caught(x["score"]) for x in nat) / len(nat)
    sr = sum(caught(x["score"]) for x in sed) / len(sed)
    r["at_threshold_0.5"] = {"supported_rejected": rej05, "supported_rejection_rate": rej05 / len(sup),
                             "natural_recall": nr, "seeded_recall": sr, "gap": sr - nr}
    r["matched_specificity"] = {}
    for q in QS:
        t, k, rej, tot = thr[q]
        m = {"threshold": float(t[0]), "supported_rejected": int(rej[0]), "realised_rejection_rate": float(rej[0] / tot[0]),
             "_k": int(k[0]), "natural_recall": float(pt["natural"][1][q][0]), "seeded_recall": float(pt["seeded"][1][q][0])}
        m["gap"] = m["seeded_recall"] - m["natural_recall"]
        r["matched_specificity"][QKEY[q]] = m
    return r, None, None



def corruptions(raw):
    tests = []

    def run(name, mutate, intervals=False):
        r2 = dict(raw)
        mutate(r2)
        chk = va4.Check()
        try:
            recompute(r2, chk, intervals=intervals, own=False)
        except Exception as e:  # a crash on corrupt input counts as rejection
            chk("crash", False, repr(e))
        fails = chk.failed
        tests.append({"name": name, "rejected": bool(fails), "failed_checks": len(fails),
                      "failed_content_checks": sum(f["kind"] == "content" for f in fails),
                      "first_failures": [f["name"] for f in fails[:4]]})

    def lines_edit(path, fn):
        def m(r2):
            ls = r2[path].splitlines()
            r2[path] = "\n".join(fn(ls)) + "\n"
        return m

    def score_change(ls):
        for i, x in enumerate(ls):
            o = json.loads(x)
            if o["label"] == 1 and o["dataset"] == "WiCE":
                o["score"] = 0.01 if o["score"] > 0.5 else 0.99
                ls[i] = json.dumps(o)
                return ls
        return ls

    def label_flip(ls):
        for i, x in enumerate(ls):
            o = json.loads(x)
            if o["label"] == 0 and o["dataset"] == "AggreFact-CNN":
                o["label"] = 1
                ls[i] = json.dumps(o)
                return ls
        return ls

    def report_edit(fn):
        def m(r2):
            rep = json.loads(r2["_report"])
            fn(rep)
            r2["_report"] = json.dumps(rep)
        return m

    def ci_edit(rep):
        rep["part_a"]["0"]["per_dataset"]["AggreFact-CNN"]["auroc_gap_ci95"][0] -= 0.01

    def verdict_edit(rep):
        rep["part_a"]["0"]["per_dataset"]["AggreFact-XSum"]["matched_specificity"]["0.10"]["verdict"] = SIGN_VERDICT[0]

    def overlap_edit(rep):
        rep["part_b_document_overlap_seed0"]["AggreFact-CNN"]["of_which_hold_a_row_in_the_sota_test_file"] = 0

    run("row reorder: SOTA base rows reversed", lines_edit("results/test/base-scores.jsonl", lambda ls: ls[::-1]))
    run("score change: one WiCE supported score moved across 0.5", lines_edit("results/test/base-scores.jsonl", score_change))
    run("membership change: first seed-0 edit dropped", lines_edit("results/test/seeded-scores-s0.jsonl", lambda ls: ls[1:]))
    run("membership change: first cohort edit of seed 0 dropped",
        lines_edit("results/test-amendment-5/seeded-scores-s0.jsonl", lambda ls: ls[1:]))
    run("label flip: one AggreFact-CNN natural error relabelled supported",
        lines_edit("results/test/base-scores.jsonl", label_flip))
    run("report: AggreFact-CNN AUROC gap lower endpoint moved by 0.01", report_edit(ci_edit), intervals=True)
    run("report: AggreFact-XSum q0.10 verdict changed", report_edit(verdict_edit), intervals=True)
    run("report: overlap count set to 0", report_edit(overlap_edit))
    return tests


def primary(rec):
    out = {}
    for d in DS_A:
        r = rec["part_a"]["0"]["per_dataset"][d]
        out[d] = {k: r[k] for k in ("documents", "supported", "natural_errors", "seeded_edits", "auroc_natural",
                                    "auroc_natural_ci95", "auroc_seeded", "auroc_seeded_ci95", "auroc_gap", "auroc_gap_ci95", "auroc_gap_verdict")}
        out[d]["matched"] = {q: {k: v for k, v in m.items() if k in ("threshold", "realised_rejection_rate", "gap",
                                                                    "gap_ci95", "verdict")}
                             for q, m in r["matched_specificity"].items()}
    out["macro"] = rec["part_a"]["0"]["macro"]
    out["cnn_minus_wice"] = {k: v for k, v in rec["part_a"]["0"]["cnn_minus_wice"].items()}
    out["within_document_pooled_seed0"] = {d: {k: rec["part_b"]["0"]["within_document"][d]["accepted"][k]
                                               for k in ("gap_pooled", "gap_pooled_ci95")} for d in DS_B}
    out["negation_excluded_seed0"] = {d: rec["part_a"]["0"]["dataset_level_0.5"]["negation_excluded"][d] for d in DS_A}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--a6", default="results/test-amendment-6")
    ap.add_argument("--out", default="results/amendment-6-validation.json")
    ap.add_argument("--no-own-stream", action="store_true")
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    out = a.out if os.path.isabs(a.out) else os.path.join(ROOT, a.out)
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {a.out}")
    raw = load(a.a6)
    chk = va4.Check()
    rec = recompute(raw, chk, intervals=True, own=not a.no_own_stream)
    tests = corruptions(raw)
    passed = not chk.failed and all(t["rejected"] for t in tests)
    inputs = {p: va4.sha(raw[p]) for p in INPUTS}
    inputs[f"{a.a6}/analysis.json"] = va4.sha(raw["_report"])
    inputs[f"{a.a6}/progress.jsonl"] = va4.sha(raw["_progress"])
    def jsonable(o):
        if isinstance(o, dict):
            return {k: jsonable(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [jsonable(v) for v in o]
        if isinstance(o, np.generic):
            return o.item()
        return o
    rec = jsonable(rec)
    record = {"validator": "validate/validate_amendment6.py", "validator_sha256": va4.file_sha(__file__),
              "uses": {"validate/validate_amendment4.py": va4.file_sha(va4.__file__)},
              "checked": f"{a.a6}/analysis.json",
              "written_from": ["AMENDMENT-6.md", "AMENDMENT-5.md", "AMENDMENT-4.md", "AMENDMENT-3.md", "PROTOCOL.md",
                               "raw score files"],
              "imports_producer": False, "inputs": inputs, "passed": passed,
              "n_checks": len(chk.items), "n_failed": len(chk.failed),
              "tolerances": {"counts, points, verdicts": EXACT, "intervals, named stream": EXACT,
                             "intervals, own stream (AUROC, matched)": CI_TOL_OWN,
                             "dataset-level intervals at 0.5, own stream": CI_TOL_DL,
                             "single-type intervals at 0.5, own stream": CI_TOL_TYPE},
              "own_stream_checked": not a.no_own_stream,
              "failed": chk.failed, "checks": chk.items, "corruption_tests": tests,
              "primary_seed0": primary(rec), "recomputed": rec}
    with open(out, "x") as f:
        json.dump(record, f, indent=1)
    print(f"passed={passed} checks={len(chk.items)} failed={len(chk.failed)} "
          f"corruptions rejected={sum(t['rejected'] for t in tests)}/{len(tests)}")
    for c in chk.failed[:25]:
        print("FAIL", c["name"], c["detail"])
    for t in tests:
        print("corruption", t["rejected"], t["failed_content_checks"], t["name"], t["first_failures"][:2])
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
