"""AMENDMENT-3: document-matched seeded-minus-natural gaps, entity-excluded gaps, the AggreFact-CNN minus
WiCE difference and the judge truncation rate, from the kept score files only (no model runs).

Within-document gap of one dataset and edit seed: over the documents (clusters) that hold at least one
natural error and at least one seeded edit, the mean of (seeded recall in the document minus natural
recall in the document), each document weighted equally. The pooled form over the same documents
(total seeded recall minus total natural recall) is reported beside it. Intervals: 10,000 percentile
resamples of the overlap documents of that dataset only, numpy default_rng([edit seed, dataset index]),
integers(0, K, K) per resample over the sorted cluster ids.

Dataset-level gaps reuse the sealed AMENDMENT-2 code (scripts/analyse_amendment2.py: Boot, gap_columns,
recalls, combined_gap) with its joint cluster resampling (bootstrap seed equal to the edit seed); the
all-type accepted-only gaps are checked against results/test-amendment-2/analysis.json.

Usage: analyse_amendment3.py [--out <package-relative or absolute dir>]   (default results/test-amendment-3)
Writes (refuses to overwrite): <out>/analysis.json, <out>/progress.jsonl.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, "../../toolkit")

from prt.integrity import append_progress, check_seal, open_new  # noqa: E402
from scripts import analyse_amendment2 as a2  # noqa: E402

SEEDS = (0, 1, 2, 3, 4)
DATASETS = ("AggreFact-CNN", "AggreFact-XSum", "WiCE")
N_BOOT = 10000
FLOOR_DOCS = 20
FLOOR_ITEMS = 30
SEALS = ("results/freeze.json", "results/freeze-amendment-1.json", "results/freeze-amendment-2.json",
         "results/freeze-amendment-3.json")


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


def doc_table(natural, seeded):
    """Per cluster: natural errors, natural caught, seeded edits, seeded caught. Only clusters with both arms."""
    t = {}
    for it in natural:
        r = t.setdefault(it["cluster"], [0, 0, 0, 0])
        r[0] += 1
        r[1] += a2.caught(it["score"])
    for it in seeded:
        r = t.setdefault(it["cluster"], [0, 0, 0, 0])
        r[2] += 1
        r[3] += a2.caught(it["score"])
    keys = sorted(k for k, r in t.items() if r[0] > 0 and r[2] > 0)
    M = np.array([t[k] for k in keys], dtype=np.int64).reshape(-1, 4)
    return keys, M


def within_stats(W, M):
    """W: (B, K) resample counts per overlap document. Returns doc-weighted and pooled gaps per row."""
    W = W.astype(float)
    nn, kn, ns, ks = (M[:, j].astype(float) for j in range(4))
    diff = ks / ns - kn / nn
    weighted = (W @ diff) / W.sum(axis=1)
    pooled = a2.div(W @ ks, W @ ns) - a2.div(W @ kn, W @ nn)
    return weighted, pooled


def within_gap(natural, seeded, rng_key):
    keys, M = doc_table(natural, seeded)
    K = len(keys)
    out = {"overlap_documents": K, "natural_errors": int(M[:, 0].sum()) if K else 0,
           "natural_caught": int(M[:, 1].sum()) if K else 0, "seeded_edits": int(M[:, 2].sum()) if K else 0,
           "seeded_caught": int(M[:, 3].sum()) if K else 0}
    out["above_floor"] = bool(K >= FLOOR_DOCS and out["natural_errors"] >= FLOOR_ITEMS and out["seeded_edits"] >= FLOOR_ITEMS)
    if K == 0:
        out.update({"gap_doc_weighted": None, "gap_doc_weighted_ci95": [None, None], "gap_pooled": None,
                    "gap_pooled_ci95": [None, None], "_boot": (np.full(N_BOOT, np.nan), np.full(N_BOOT, np.nan))})
        return out
    w0, p0 = within_stats(np.ones((1, K)), M)
    rng = np.random.default_rng(rng_key)
    W = np.empty((N_BOOT, K), dtype=np.int64)
    for b in range(N_BOOT):
        W[b] = np.bincount(rng.integers(0, K, K), minlength=K)
    wb, pb = within_stats(W, M)
    out.update({"natural_recall": out["natural_caught"] / out["natural_errors"],
                "seeded_recall": out["seeded_caught"] / out["seeded_edits"],
                "gap_doc_weighted": float(w0[0]), "gap_doc_weighted_ci95": a2.ci(wb),
                "gap_pooled": float(p0[0]), "gap_pooled_ci95": a2.ci(pb), "_boot": (wb, pb)})
    return out


def verdict(entry, dataset_gap):
    if not entry["above_floor"] or entry["gap_doc_weighted"] is None:
        return "below floor, descriptive only"
    lo, hi = entry["gap_doc_weighted_ci95"]
    if lo is None or not (lo > 0 or hi < 0):
        return "interval includes 0"
    same = np.sign(entry["gap_doc_weighted"]) == np.sign(dataset_gap)
    return "holds the dataset sign" if same else "reverses the dataset sign"


def overlap_counts(base, A, R):
    out = {}
    for d in DATASETS:
        nat = {b["cluster"] for b in base if b["dataset"] == d and b["label"] == 0}
        sup = {b["cluster"] for b in base if b["dataset"] == d and b["label"] == 1}
        acc = {s["cluster"] for s in A if s["dataset"] == d}
        rej = {s["cluster"] for s in R if s["dataset"] == d}
        out[d] = {"documents": len({b["cluster"] for b in base if b["dataset"] == d}), "documents_with_natural_error": len(nat),
                  "documents_with_supported_claim": len(sup), "documents_with_accepted_source_edit": len(acc),
                  "documents_with_both_natural_and_accepted_edit": len(nat & acc),
                  "documents_with_both_natural_and_any_edit": len(nat & (acc | rej)),
                  "natural_errors_in_overlap": sum(b["cluster"] in acc for b in base if b["dataset"] == d and b["label"] == 0),
                  "natural_errors_total": sum(1 for b in base if b["dataset"] == d and b["label"] == 0)}
    return out


def dataset_level(natural, A, sd, exclude_entity):
    items = [dict(s, kind="A") for s in A if not (exclude_entity and s["edit"] == "entity")]
    bt = a2.Boot(natural + items, a2.gap_columns(False))
    S, P = bt.resample(sd), bt.point()
    per, boots = {}, {}
    for d in DATASETS:
        nat_p, sp, sn = a2.recalls(bt, P, d, "accepted")
        nat_b, sb, _ = a2.recalls(bt, S, d, "accepted")
        boots[d] = sb - nat_b
        per[d] = {"seeded_n": int(sn[0]), "natural_recall": float(nat_p[0]), "seeded_recall": float(sp[0]),
                  "gap": float(sp[0] - nat_p[0]), "gap_ci95": a2.ci(boots[d])}
    macro = {"macro": float(a2.combined_gap(bt, P, "accepted", "macro")[0]), "macro_ci95": a2.ci(a2.combined_gap(bt, S, "accepted", "macro"))}
    diff = {"point": per["AggreFact-CNN"]["gap"] - per["WiCE"]["gap"], "ci95": a2.ci(boots["AggreFact-CNN"] - boots["WiCE"])}
    return per, macro, diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/test-amendment-3")
    args = ap.parse_args()
    require_seals()
    out = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    target = os.path.join(out, "analysis.json")
    if os.path.exists(target):
        sys.exit(f"refusing to overwrite existing {target}")
    os.makedirs(out, exist_ok=True)
    prog = os.path.join(out, "progress.jsonl")
    t0 = time.time()
    inputs = ["results/test/base-scores.jsonl", "results/test-amendment-2/analysis.json", "results/test-amendment-2/judge-marks.jsonl"] + \
             [f"results/test/seeded-scores-s{s}.jsonl" for s in SEEDS] + \
             [f"results/test-amendment-2/seeded-rejected-scores-s{s}.jsonl" for s in SEEDS]
    hashes = {p: sha256(p) for p in inputs}
    append_progress(prog, {"stage": "inputs", "sha256": hashes})
    base = read_jsonl("results/test/base-scores.jsonl")
    a2_result = json.load(open(os.path.join(ROOT, "results/test-amendment-2/analysis.json")))
    natural = [dict(b, kind="natural") for b in base if b["label"] == 0]
    clusters_by_dataset = {}
    for b in base:
        clusters_by_dataset.setdefault(b["cluster"], set()).add(b["dataset"])
    result = {"n_boot": N_BOOT, "threshold": a2.T, "floor": {"documents": FLOOR_DOCS, "natural_errors": FLOOR_ITEMS, "seeded_edits": FLOOR_ITEMS},
              "inputs": hashes, "clusters_in_more_than_one_dataset": sum(len(v) > 1 for v in clusters_by_dataset.values()), "seeds": {}}

    for sd in SEEDS:
        A = read_jsonl(f"results/test/seeded-scores-s{sd}.jsonl")
        R = read_jsonl(f"results/test-amendment-2/seeded-rejected-scores-s{sd}.jsonl")
        rec = {"overlap_counts": overlap_counts(base, A, R)}
        per_all, macro_all, diff_all = dataset_level(natural, A, sd, exclude_entity=False)
        per_ne, macro_ne, diff_ne = dataset_level(natural, A, sd, exclude_entity=True)
        ref = a2_result["seeds"][str(sd)]["per_dataset"]
        rec["amendment2_check_max_abs_diff"] = max(
            max(abs(per_all[d]["gap"] - ref[d]["accepted_gap"]), *(abs(x - y) for x, y in zip(per_all[d]["gap_ci95"], ref[d]["accepted_gap_ci95"])))
            for d in DATASETS)
        rec["dataset_level"] = {"all_types": per_all, "entity_excluded": per_ne, "macro_all_types": macro_all, "macro_entity_excluded": macro_ne}
        within, wboot = {}, {}
        for j, d in enumerate(DATASETS):
            nat_d = [n for n in natural if n["dataset"] == d]
            arms = {"accepted": [s for s in A if s["dataset"] == d],
                    "accepted_entity_excluded": [s for s in A if s["dataset"] == d and s["edit"] != "entity"],
                    "unfiltered": [s for s in A if s["dataset"] == d] + [s for s in R if s["dataset"] == d]}
            within[d] = {}
            for name, seeded in arms.items():
                e = within_gap(nat_d, seeded, [sd, j])
                boot = e.pop("_boot")
                if name == "accepted":
                    wboot[d] = boot[0]
                ref_gap = per_ne[d]["gap"] if name == "accepted_entity_excluded" else per_all[d]["gap"]
                e["dataset_level_gap"] = ref_gap
                e["verdict"] = verdict(e, ref_gap)
                within[d][name] = e
        rec["within_document"] = within
        cnn, wice = within["AggreFact-CNN"]["accepted"], within["WiCE"]["accepted"]
        wdiff = {"point": None, "ci95": [None, None], "both_above_floor": bool(cnn["above_floor"] and wice["above_floor"])}
        if cnn["gap_doc_weighted"] is not None and wice["gap_doc_weighted"] is not None:
            wdiff["point"] = cnn["gap_doc_weighted"] - wice["gap_doc_weighted"]
            wdiff["ci95"] = a2.ci(wboot["AggreFact-CNN"] - wboot["WiCE"])
        rec["cnn_minus_wice"] = {"dataset_level_accepted": diff_all, "dataset_level_accepted_entity_excluded": diff_ne,
                                 "within_document_accepted": wdiff}
        result["seeds"][str(sd)] = rec
        append_progress(prog, {"stage": f"seed-{sd}", "seconds": round(time.time() - t0, 1)})

    stable = {}
    for d in DATASETS:
        for name in ("accepted", "accepted_entity_excluded", "unfiltered"):
            vs = [result["seeds"][str(s)]["within_document"][d][name]["verdict"] for s in SEEDS]
            gs = [result["seeds"][str(s)]["within_document"][d][name]["gap_doc_weighted"] for s in SEEDS]
            gs_ok = [g for g in gs if g is not None]
            stable[f"{d}|{name}"] = {"verdicts": vs, "same_verdict_all_seeds": len(set(vs)) == 1,
                                     "gap_min": min(gs_ok) if gs_ok else None, "gap_max": max(gs_ok) if gs_ok else None}
    result["seed_stability"] = stable

    judge = read_jsonl("results/test-amendment-2/judge-marks.jsonl")
    dataset_of = lambda uid: uid.split(":")[0]
    jt = {"n_judged": len(judge), "doc_truncated": sum(bool(r.get("doc_truncated")) for r in judge),
          "parse_failures": sum(not r.get("parse_ok") for r in judge), "by_dataset": {}}
    jt["truncation_rate"] = jt["doc_truncated"] / jt["n_judged"] if judge else None
    jt["truncation_wilson95"] = a2.wilson(jt["doc_truncated"], jt["n_judged"])
    for d in DATASETS:
        rs = [r for r in judge if dataset_of(r["uid"]) == d]
        jt["by_dataset"][d] = {"n": len(rs), "doc_truncated": sum(bool(r.get("doc_truncated")) for r in rs)}
    result["judge_truncation"] = jt

    with open_new(target) as f:
        json.dump(a2.plain(result), f, indent=1)
    append_progress(prog, {"stage": "done", "seconds": round(time.time() - t0, 1)})
    s0 = result["seeds"]["0"]
    print(json.dumps(a2.plain({"overlap_counts": s0["overlap_counts"],
                               "within_document": {d: s0["within_document"][d]["accepted"] for d in DATASETS},
                               "cnn_minus_wice": s0["cnn_minus_wice"], "amendment2_check": s0["amendment2_check_max_abs_diff"],
                               "judge_truncation": jt["truncation_rate"]}), indent=1))


if __name__ == "__main__":
    main()
