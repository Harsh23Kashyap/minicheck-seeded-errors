"""AMENDMENT-6: the seeded-minus-natural gap away from the 0.5 threshold, from the kept score files only.

Part A (SOTA test files, three datasets, edit seeds 0 to 4): AUROC of natural errors and of seeded edits
against the same supported claims, the AUROC gap, matched-specificity recalls at supported rejection rates
0.10 and 0.25, macro means, AggreFact-CNN minus WiCE natural differences; negation-excluded and single-type
dataset-level gaps at 0.5 with the sealed AMENDMENT-3 code path (checked against AMENDMENT-3 by rerunning
it with entity swaps excluded).
Part B (AMENDMENT-5 cohort): pooled within-document gap recomputed with the sealed within_gap and checked
against the kept analysis.json; negation-excluded within-document gaps; AUROC per dataset; document overlap
of the not_in_sota_file stratum.

Resampling streams: numpy default_rng([6, edit seed, dataset index]) (Part A) and
default_rng([6, 100 + edit seed, dataset index]) (Part B), integers(0, K, K) per resample over the sorted
cluster ids of all the dataset's rows and edits; every arm of a dataset uses the same resample.

Usage: analyse_amendment6.py [--out results/test-amendment-6]
Writes (refuses to overwrite): <out>/analysis.json, <out>/progress.jsonl.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, "../../toolkit")

from prt.integrity import append_progress, check_seal, open_new  # noqa: E402
from scripts import analyse_amendment2 as a2  # noqa: E402
from scripts import analyse_amendment3 as a3  # noqa: E402

SEEDS = (0, 1, 2, 3, 4)
DATASETS = ("AggreFact-CNN", "AggreFact-XSum", "WiCE")
DATASETS_B = ("AggreFact-CNN", "AggreFact-XSum")
TYPES = ("number", "date", "entity", "negation")
QS = (0.10, 0.25)
N_BOOT = 10000
TYPE_FLOOR = 20
SEALS = ("results/freeze.json", "results/freeze-amendment-1.json", "results/freeze-amendment-2.json",
         "results/freeze-amendment-3.json", "results/freeze-amendment-4.json", "results/freeze-amendment-5.json",
         "results/freeze-amendment-6.json")


def require_seals():
    for seal in SEALS:
        if not os.path.exists(os.path.join(ROOT, seal)):
            sys.exit(f"refusing to run: no seal at {seal}")
        changed = check_seal(ROOT, seal)
        if changed:
            sys.exit(f"refusing to run: {seal} broken: " + "; ".join(changed))


def read_jsonl(rel):
    with open(os.path.join(ROOT, rel)) as f:
        return [json.loads(line) for line in f]


def sha256(rel):
    h = hashlib.sha256()
    with open(os.path.join(ROOT, rel), "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def weights(K, rng_key, n_boot=N_BOOT):
    """Row 0 is the point estimate (all ones); rows 1..n_boot are cluster resample counts."""
    rng = np.random.default_rng(rng_key)
    W = np.empty((n_boot + 1, K), dtype=np.int64)
    W[0] = 1
    for b in range(n_boot):
        W[b + 1] = np.bincount(rng.integers(0, K, K), minlength=K)
    return W


def onehot(idx, K):
    A = np.zeros((len(idx), K), dtype=np.float64)
    A[np.arange(len(idx)), idx] = 1.0
    return A


def auroc(W, x, xc, s, sc, K):
    """P(error score < supported score) + 0.5 P(tie), each item weighted by its cluster's resample count."""
    I = (x[:, None] < s[None, :]).astype(np.float64) + 0.5 * (x[:, None] == s[None, :])
    Cc = onehot(xc, K).T @ I @ onehot(sc, K)
    Wf = W.astype(np.float64)
    num = ((Wf @ Cc) * Wf).sum(axis=1)
    nx = np.bincount(xc, minlength=K).astype(np.float64)
    ns = np.bincount(sc, minlength=K).astype(np.float64)
    return a2.div(num, (Wf @ nx) * (Wf @ ns))


def matched_threshold(W, s, sc, q):
    """Per resample: the k-th lowest supported score, k = floor(q * resampled supported count); -inf if k = 0."""
    order = np.argsort(s, kind="stable")
    ss, scs = s[order], sc[order]
    cum = np.cumsum(W[:, scs], axis=1)
    k = np.floor(q * cum[:, -1] + 1e-9).astype(np.int64)
    idx = np.minimum((cum < k[:, None]).sum(axis=1), len(ss) - 1)
    t = np.where(k > 0, ss[idx], -np.inf)
    return t


def recall_at(W, x, xc, t):
    w = W[:, xc].astype(np.float64)
    return a2.div((w * (x[None, :] <= t[:, None])).sum(axis=1), w.sum(axis=1))


def ci(arr):
    return a2.ci(arr[1:])


def verdict(point, interval, ref):
    lo, hi = interval
    if point is None or lo is None or not (lo > 0 or hi < 0):
        return "interval includes 0"
    return "survives with the same sign" if np.sign(point) == np.sign(ref) else "reverses"


def threshold_free(base, seeded, datasets, key_prefix, ref=None):
    """Per dataset: AUROCs, matched-specificity recalls, gaps. Returns (entries, draws) with draws for combining."""
    out, draws = {}, {}
    for j, d in enumerate(datasets):
        rows = [b for b in base if b["dataset"] == d]
        sed = [s for s in seeded if s["dataset"] == d]
        keys = sorted({r["cluster"] for r in rows} | {r["cluster"] for r in sed})
        ix = {c: i for i, c in enumerate(keys)}
        K = len(keys)
        arr = lambda items: (np.array([i["score"] for i in items], dtype=np.float64), np.array([ix[i["cluster"]] for i in items], dtype=np.int64))
        s, sc = arr([r for r in rows if r["label"] == 1])
        n, nc = arr([r for r in rows if r["label"] == 0])
        e, ec = arr(sed)
        W = weights(K, key_prefix + [j])
        au_n, au_e = auroc(W, n, nc, s, sc, K), auroc(W, e, ec, s, sc, K)
        ent = {"documents": K, "supported": len(s), "natural_errors": len(n), "seeded_edits": len(e),
               "auroc_natural": float(au_n[0]), "auroc_natural_ci95": ci(au_n),
               "auroc_seeded": float(au_e[0]), "auroc_seeded_ci95": ci(au_e),
               "auroc_gap": float(au_e[0] - au_n[0]), "auroc_gap_ci95": ci(au_e - au_n),
               "at_threshold_0.5": {"supported_rejected": int((s <= a2.T).sum()), "supported_rejection_rate": float((s <= a2.T).mean()),
                                    "natural_recall": float((n <= a2.T).mean()), "seeded_recall": float((e <= a2.T).mean()),
                                    "gap": float((e <= a2.T).mean() - (n <= a2.T).mean())},
               "matched_specificity": {}}
        dd = {"auroc_natural": au_n, "auroc_seeded": au_e, "auroc_gap": au_e - au_n}
        for q in QS:
            t = matched_threshold(W, s, sc, q)
            rn, re = recall_at(W, n, nc, t), recall_at(W, e, ec, t)
            m = {"threshold": float(t[0]), "supported_rejected": int((s <= t[0]).sum()), "realised_rejection_rate": float((s <= t[0]).mean()),
                 "natural_recall": float(rn[0]), "natural_recall_ci95": ci(rn), "seeded_recall": float(re[0]), "seeded_recall_ci95": ci(re),
                 "gap": float(re[0] - rn[0]), "gap_ci95": ci(re - rn)}
            dd[f"q{q}|natural_recall"], dd[f"q{q}|seeded_recall"], dd[f"q{q}|gap"] = rn, re, re - rn
            if ref is not None:
                m["verdict"] = verdict(m["gap"], m["gap_ci95"], ref[d])
            ent["matched_specificity"][f"{q:.2f}"] = m
        if ref is not None:
            ent["reference_gap_at_0.5"] = ref[d]
            ent["auroc_gap_verdict"] = verdict(ent["auroc_gap"], ent["auroc_gap_ci95"], ref[d])
        out[d], draws[d] = ent, dd
    return out, draws


def combine(draws, datasets):
    names = draws[datasets[0]].keys()
    macro = {}
    for nm in names:
        if not nm.endswith("gap") and nm not in ("auroc_natural", "auroc_seeded"):
            continue
        v = np.mean([draws[d][nm] for d in datasets], axis=0)
        macro[nm] = {"point": float(v[0]), "ci95": ci(v)}
    return macro


def dataset_level(natural, A, sd, keep):
    """The AMENDMENT-3 dataset_level code path with an edit filter (keep: edit -> bool)."""
    items = [dict(s, kind="A") for s in A if keep(s["edit"])]
    bt = a2.Boot(natural + items, a2.gap_columns(False))
    S, P = bt.resample(sd), bt.point()
    per = {}
    for d in DATASETS:
        nat_p, sp, sn = a2.recalls(bt, P, d, "accepted")
        nat_b, sb, _ = a2.recalls(bt, S, d, "accepted")
        per[d] = {"seeded_n": int(sn[0]), "natural_recall": float(nat_p[0]), "seeded_recall": a2.plain(float(sp[0])),
                  "gap": a2.plain(float(sp[0] - nat_p[0])), "gap_ci95": a2.ci(sb - nat_b)}
    macro = {"macro": a2.plain(float(a2.combined_gap(bt, P, "accepted", "macro")[0])),
             "macro_ci95": a2.ci(a2.combined_gap(bt, S, "accepted", "macro"))}
    return per, macro


def max_diff(mine, ref):
    worst = 0.0
    for d in DATASETS:
        worst = max(worst, abs(mine[d]["gap"] - ref[d]["gap"]),
                    *(abs(x - y) for x, y in zip(mine[d]["gap_ci95"], ref[d]["gap_ci95"])))
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/test-amendment-6")
    args = ap.parse_args()
    require_seals()
    out = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    target = os.path.join(out, "analysis.json")
    if os.path.exists(target):
        sys.exit(f"refusing to overwrite existing {target}")
    os.makedirs(out, exist_ok=True)
    prog = os.path.join(out, "progress.jsonl")
    t0 = time.time()
    a5 = "results/test-amendment-5"
    inputs = ["results/test/base-scores.jsonl", "results/test-amendment-2/analysis.json", "results/test-amendment-3/analysis.json",
              "results/test-amendment-5-analysis/analysis.json", f"{a5}/cohort.jsonl", f"{a5}/base-scores.jsonl"] + \
             [f"results/test/seeded-scores-s{s}.jsonl" for s in SEEDS] + [f"{a5}/seeded-scores-s{s}.jsonl" for s in SEEDS]
    hashes = {p: sha256(p) for p in inputs}
    append_progress(prog, {"stage": "inputs", "sha256": hashes})

    base = read_jsonl("results/test/base-scores.jsonl")
    natural = [dict(b, kind="natural") for b in base if b["label"] == 0]
    a2r = json.load(open(os.path.join(ROOT, "results/test-amendment-2/analysis.json")))
    a3r = json.load(open(os.path.join(ROOT, "results/test-amendment-3/analysis.json")))
    a5r = json.load(open(os.path.join(ROOT, "results/test-amendment-5-analysis/analysis.json")))
    cl = {}
    for b in base:
        cl.setdefault(b["cluster"], set()).add(b["dataset"])
    result = {"n_boot": N_BOOT, "threshold": a2.T, "matched_rejection_rates": list(QS), "type_floor": TYPE_FLOOR,
              "inputs": hashes, "clusters_in_more_than_one_dataset": sum(len(v) > 1 for v in cl.values()),
              "part_a": {}, "part_b": {}, "checks": {}}

    # Part A
    for sd in SEEDS:
        A = read_jsonl(f"results/test/seeded-scores-s{sd}.jsonl")
        ref = {d: a2r["seeds"][str(sd)]["per_dataset"][d]["accepted_gap"] for d in DATASETS}
        per, draws = threshold_free(base, A, DATASETS, [6, sd], ref)
        macro = combine(draws, DATASETS)
        cw = {"auroc_natural": draws["AggreFact-CNN"]["auroc_natural"] - draws["WiCE"]["auroc_natural"],
              "natural_recall_q0.10": draws["AggreFact-CNN"]["q0.1|natural_recall"] - draws["WiCE"]["q0.1|natural_recall"],
              "auroc_seeded": draws["AggreFact-CNN"]["auroc_seeded"] - draws["WiCE"]["auroc_seeded"],
              "auroc_gap": draws["AggreFact-CNN"]["auroc_gap"] - draws["WiCE"]["auroc_gap"]}
        cnn_minus_wice = {k: {"point": float(v[0]), "ci95": ci(v)} for k, v in cw.items()}
        nat05 = per["AggreFact-CNN"]["at_threshold_0.5"]["natural_recall"] - per["WiCE"]["at_threshold_0.5"]["natural_recall"]
        cnn_minus_wice["natural_recall_at_0.5_point"] = nat05
        for k in ("auroc_natural", "natural_recall_q0.10"):
            e = cnn_minus_wice[k]
            e["verdict"] = verdict(e["point"], e["ci95"], nat05).replace("survives with the same sign", "same sign as at 0.5, interval excludes 0")

        ent_per, ent_macro = dataset_level(natural, A, sd, lambda t: t != "entity")
        neg_per, neg_macro = dataset_level(natural, A, sd, lambda t: t != "negation")
        a3_ent = a3r["seeds"][str(sd)]["dataset_level"]
        check = max(max_diff(ent_per, a3_ent["entity_excluded"]),
                    abs(ent_macro["macro"] - a3_ent["macro_entity_excluded"]["macro"]),
                    *(abs(x - y) for x, y in zip(ent_macro["macro_ci95"], a3_ent["macro_entity_excluded"]["macro_ci95"])))
        single = {}
        for t in TYPES:
            tp, _ = dataset_level(natural, A, sd, lambda e, t=t: e == t)
            for d in DATASETS:
                tp[d]["above_floor"] = tp[d]["seeded_n"] >= TYPE_FLOOR
            single[t] = tp
        result["part_a"][str(sd)] = {"per_dataset": per, "macro": macro, "cnn_minus_wice": cnn_minus_wice,
                                     "dataset_level_0.5": {"entity_excluded": ent_per, "macro_entity_excluded": ent_macro,
                                                           "negation_excluded": neg_per, "macro_negation_excluded": neg_macro,
                                                           "single_type": single}}
        result["checks"][f"seed{sd}|entity_excluded_equals_amendment3_max_abs_diff"] = check
        append_progress(prog, {"stage": f"part-a-seed-{sd}", "seconds": round(time.time() - t0, 1)})

    # Part B
    cohort = read_jsonl(f"{a5}/cohort.jsonl")
    base5 = read_jsonl(f"{a5}/base-scores.jsonl")
    nat5 = [dict(b, kind="natural") for b in base5 if b["label"] == 0]
    meta = {r["uid"]: r for r in cohort}
    for sd in SEEDS:
        S5 = read_jsonl(f"{a5}/seeded-scores-s{sd}.jsonl")
        rec = {"within_document": {}}
        neg_ref = result["part_a"][str(sd)]["dataset_level_0.5"]["negation_excluded"]
        for j, d in enumerate(DATASETS_B):
            nat_d = [n for n in nat5 if n["dataset"] == d]
            acc = [s for s in S5 if s["dataset"] == d]
            e = a3.within_gap(nat_d, acc, [sd, j, 0])
            e.pop("_boot")
            kept = a5r["seeds"][str(sd)][d]["all_groups|accepted"]
            diff = max(abs(e["gap_pooled"] - kept["gap_pooled"]), abs(e["gap_doc_weighted"] - kept["gap_doc_weighted"]),
                       *(abs(x - y) for x, y in zip(e["gap_pooled_ci95"] + e["gap_doc_weighted_ci95"],
                                                     kept["gap_pooled_ci95"] + kept["gap_doc_weighted_ci95"])))
            result["checks"][f"seed{sd}|{d}|within_document_equals_amendment5_max_abs_diff"] = diff
            ng = a3.within_gap(nat_d, [s for s in acc if s["edit"] != "negation"], [sd, j, 0, 2])
            ng.pop("_boot")
            ng["reference_sota_negation_excluded_gap"] = neg_ref[d]["gap"]
            ng["verdict"] = a3.verdict(ng, neg_ref[d]["gap"])
            ent = a5r["seeds"][str(sd)][d]["all_groups|accepted_entity_excluded"]
            pick = ("overlap_documents", "natural_errors", "seeded_edits", "gap_doc_weighted", "gap_doc_weighted_ci95",
                    "gap_pooled", "gap_pooled_ci95", "verdict")
            rec["within_document"][d] = {"accepted": {k: e[k] for k in pick if k in e} | {"natural_recall": e["natural_recall"], "seeded_recall": e["seeded_recall"]},
                                         "negation_excluded": ng, "entity_excluded_from_amendment5": {k: ent[k] for k in pick}}
            rec["within_document"][d]["accepted"]["verdict"] = kept["verdict"]
        per5, draws5 = threshold_free(base5, S5, DATASETS_B, [6, 100 + sd])
        rec["threshold_free"] = per5
        result["part_b"][str(sd)] = rec
        append_progress(prog, {"stage": f"part-b-seed-{sd}", "seconds": round(time.time() - t0, 1)})

    # document overlap of the not_in_sota_file stratum (seed 0 overlap documents)
    S50 = read_jsonl(f"{a5}/seeded-scores-s0.jsonl")
    sota_clusters = {b["cluster"] for b in base}
    ov = {}
    for d in DATASETS_B:
        nat_h = [n for n in nat5 if n["dataset"] == d and meta[n["uid"]]["sota_uid"] is None]
        sed_h = [s for s in S50 if s["dataset"] == d and meta[s["source_uid"]]["sota_uid"] is None]
        keys, _ = a3.doc_table(nat_h, sed_h)
        with_sota_row = {r["cluster"] for r in cohort if r["dataset"] == d and r["sota_uid"] is not None}
        coh_docs = {r["cluster"] for r in cohort if r["dataset"] == d}
        ov[d] = {"not_in_sota_file_overlap_documents": len(keys),
                 "of_which_hold_a_row_in_the_sota_test_file": len(set(keys) & with_sota_row),
                 "of_which_are_clusters_of_results_test_base_scores": len(set(keys) & sota_clusters),
                 "cohort_documents": len(coh_docs), "cohort_documents_in_results_test_base_scores": len(coh_docs & sota_clusters)}
    result["part_b_document_overlap_seed0"] = ov

    s0 = result["part_a"]["0"]
    stab = {}
    for d in DATASETS:
        vs = [result["part_a"][str(s)]["per_dataset"][d]["auroc_gap_verdict"] for s in SEEDS]
        gs = [result["part_a"][str(s)]["per_dataset"][d]["auroc_gap"] for s in SEEDS]
        stab[f"{d}|auroc_gap"] = {"verdicts": vs, "same_verdict_all_seeds": len(set(vs)) == 1, "min": min(gs), "max": max(gs)}
        for q in ("0.10", "0.25"):
            vs = [result["part_a"][str(s)]["per_dataset"][d]["matched_specificity"][q]["verdict"] for s in SEEDS]
            gs = [result["part_a"][str(s)]["per_dataset"][d]["matched_specificity"][q]["gap"] for s in SEEDS]
            stab[f"{d}|matched_{q}_gap"] = {"verdicts": vs, "same_verdict_all_seeds": len(set(vs)) == 1, "min": min(gs), "max": max(gs)}
    result["seed_stability_part_a"] = stab
    result["checks_passed"] = all(v == 0.0 for v in result["checks"].values())

    with open_new(target) as f:
        json.dump(a2.plain(result), f, indent=1)
    append_progress(prog, {"stage": "done", "seconds": round(time.time() - t0, 1)})
    summary = {"per_dataset_seed0": {d: {k: s0["per_dataset"][d][k] for k in ("auroc_natural", "auroc_seeded", "auroc_gap", "auroc_gap_ci95", "auroc_gap_verdict")}
                                     | {q: {k: s0["per_dataset"][d]["matched_specificity"][q][k] for k in ("gap", "gap_ci95", "verdict")} for q in ("0.10", "0.25")}
                                     for d in DATASETS},
               "macro_seed0": s0["macro"], "cnn_minus_wice_seed0": s0["cnn_minus_wice"],
               "negation_excluded_seed0": s0["dataset_level_0.5"]["negation_excluded"], "negation_excluded_macro_seed0": s0["dataset_level_0.5"]["macro_negation_excluded"],
               "within_document_seed0": result["part_b"]["0"]["within_document"], "document_overlap": ov,
               "checks_passed": result["checks_passed"]}
    print(json.dumps(a2.plain(summary), indent=1))


if __name__ == "__main__":
    main()
