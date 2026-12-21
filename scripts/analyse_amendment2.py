"""AMENDMENT-2, part 3: analysis of the accepted-only and unfiltered seeded constructions, the judge
re-marking, per-dataset miss-estimate intervals, the WiCE breakdown and the AggreFact-CNN row count.

Reads only kept score files and marks; no model runs here. Every interval is a 10,000-resample
document-cluster percentile bootstrap that draws resamples exactly as the sealed
src/stats.cluster_bootstrap does (numpy default_rng(boot_seed), integers(0, K, K) per resample over the
sorted cluster ids), with sums over clusters computed as matrix products. The first check reproduces
the sealed seed-0 macro gap interval and miss-ratio interval from results/test-amendment-1/summary.json.

Writes (refuses to overwrite): results/test-amendment-2/analysis.json, results/test-amendment-2/analyse-progress.jsonl.
"""
import csv
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, "../../toolkit")

from prt.integrity import append_progress, check_seal, open_new  # noqa: E402

OUT = "results/test-amendment-2"
SEEDS = (0, 1, 2, 3, 4)
DATASETS = ("AggreFact-CNN", "AggreFact-XSum", "WiCE")
TYPES = ("number", "date", "entity", "negation")
N_BOOT = 10000
T = 0.5
VALIDITY_FLOOR = 0.80


def require_seals():
    for seal in ("results/freeze.json", "results/freeze-amendment-1.json", "results/freeze-amendment-2.json"):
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


def caught(score):
    return score <= T


def plain(x):
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return x if math.isfinite(x) else None
    return x


def wilson(k, n, z=1.959964):
    if n == 0:
        return [None, None]
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [mid - half, mid + half]


class Boot:
    """Integer cluster counts for named 0/1 columns, resampled with the sealed resampling stream."""

    def __init__(self, items, columns):
        keys = sorted({i["cluster"] for i in items})
        index = {k: j for j, k in enumerate(keys)}
        self.names = list(columns)
        self.col = {n: c for c, n in enumerate(self.names)}
        M = np.zeros((len(keys), len(self.names)), dtype=np.int64)
        for it in items:
            j = index[it["cluster"]]
            for n, fn in columns.items():
                v = fn(it)
                if v:
                    M[j, self.col[n]] += 1
        self.M = M
        self.K = len(keys)

    def point(self):
        return self.M.sum(axis=0)[None, :]

    def resample(self, seed, n_boot=N_BOOT):
        rng = np.random.default_rng(seed)
        S = np.empty((n_boot, len(self.names)), dtype=np.int64)
        for b in range(n_boot):
            pick = rng.integers(0, self.K, self.K)
            S[b] = np.bincount(pick, minlength=self.K) @ self.M
        return S

    def get(self, S, name):
        return S[:, self.col[name]]


def ci(arr):
    arr = np.asarray(arr, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return [None, None]
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return [float(lo), float(hi)]


def div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)


def gap_columns(include_rejected, by_type=False):
    cols = {}
    for d in DATASETS:
        cols[f"{d}|nat_n"] = lambda i, d=d: i["dataset"] == d and i["kind"] == "natural"
        cols[f"{d}|nat_k"] = lambda i, d=d: i["dataset"] == d and i["kind"] == "natural" and caught(i["score"])
        for src in ("A", "R") if include_rejected else ("A",):
            cols[f"{d}|{src}_n"] = lambda i, d=d, s=src: i["dataset"] == d and i["kind"] == s
            cols[f"{d}|{src}_k"] = lambda i, d=d, s=src: i["dataset"] == d and i["kind"] == s and caught(i["score"])
            if by_type:
                for t in TYPES:
                    cols[f"{d}|{src}_n|{t}"] = lambda i, d=d, s=src, t=t: i["dataset"] == d and i["kind"] == s and i["edit"] == t
                    cols[f"{d}|{src}_k|{t}"] = lambda i, d=d, s=src, t=t: (i["dataset"] == d and i["kind"] == s
                                                                         and i["edit"] == t and caught(i["score"]))
        if d == "WiCE":
            for lab in ("partially_supported", "not_supported"):
                cols[f"WiCE|nat_n|{lab}"] = lambda i, lab=lab: i["dataset"] == "WiCE" and i["kind"] == "natural" and i.get("orig_label") == lab
                cols[f"WiCE|nat_k|{lab}"] = lambda i, lab=lab: (i["dataset"] == "WiCE" and i["kind"] == "natural"
                                                                and i.get("orig_label") == lab and caught(i["score"]))
    return cols


def recalls(bt, S, d, construction, edit=None):
    sfx = f"|{edit}" if edit else ""
    nat = div(bt.get(S, f"{d}|nat_k"), bt.get(S, f"{d}|nat_n"))
    if construction == "accepted":
        n, k = bt.get(S, f"{d}|A_n{sfx}"), bt.get(S, f"{d}|A_k{sfx}")
    elif construction == "rejected":
        n, k = bt.get(S, f"{d}|R_n{sfx}"), bt.get(S, f"{d}|R_k{sfx}")
    else:
        n = bt.get(S, f"{d}|A_n{sfx}") + bt.get(S, f"{d}|R_n{sfx}")
        k = bt.get(S, f"{d}|A_k{sfx}") + bt.get(S, f"{d}|R_k{sfx}")
    return nat, div(k, n), n


def combined_gap(bt, S, construction, weighting):
    num = np.zeros(S.shape[0])
    den = np.zeros(S.shape[0])
    for d in DATASETS:
        nat, sed, sed_n = recalls(bt, S, d, construction)
        nat_n = bt.get(S, f"{d}|nat_n")
        ok = (nat_n > 0) & (sed_n > 0)
        w = np.where(ok, 1.0 if weighting == "macro" else nat_n, 0.0)
        num += np.where(ok, w * (sed - nat), 0.0)
        den += w
    return div(num, den)


def miss_columns():
    cols = {}
    for d in DATASETS:
        base = lambda i, d=d: i["dataset"] == d and i["kind"] == "base"
        cols[f"{d}|nat_k"] = lambda i, b=base: b(i) and i["label"] == 0 and caught(i["score"])
        cols[f"{d}|rej"] = lambda i, b=base: b(i) and caught(i["score"])
        cols[f"{d}|true_miss"] = lambda i, b=base: b(i) and i["label"] == 0 and not caught(i["score"])
        for src in ("A", "R"):
            cols[f"{d}|{src}_n"] = lambda i, d=d, s=src: i["dataset"] == d and i["kind"] == s
            cols[f"{d}|{src}_k"] = lambda i, d=d, s=src: i["dataset"] == d and i["kind"] == s and caught(i["score"])
    return cols


def miss_estimates(bt, S, d, construction, observable):
    n = bt.get(S, f"{d}|A_n") + (bt.get(S, f"{d}|R_n") if construction == "unfiltered" else 0)
    k = bt.get(S, f"{d}|A_k") + (bt.get(S, f"{d}|R_k") if construction == "unfiltered" else 0)
    hits = bt.get(S, f"{d}|rej") if observable else bt.get(S, f"{d}|nat_k")
    with np.errstate(divide="ignore", invalid="ignore"):
        est = np.where(k > 0, hits * n / np.where(k > 0, k, 1) - hits, np.inf)
    return est, bt.get(S, f"{d}|true_miss")


def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = np.mean(a == b)
    pe = np.mean(a) * np.mean(b) + np.mean(~a) * np.mean(~b)
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def main():
    require_seals()
    out = os.path.join(ROOT, OUT)
    target = os.path.join(out, "analysis.json")
    if os.path.exists(target):
        sys.exit(f"refusing to overwrite existing {target}")
    prog = os.path.join(out, "analyse-progress.jsonl")
    t_start = time.time()
    inputs = ["results/test/base-scores.jsonl", "results/test-amendment-1/summary.json", "results/test-amendment-2/judge-marks.jsonl",
              "private/audit-sheet-marked.jsonl"] + [f"results/test/seeded-scores-s{s}.jsonl" for s in SEEDS] + \
             [f"results/test-amendment-2/seeded-rejected-scores-s{s}.jsonl" for s in SEEDS]
    append_progress(prog, {"stage": "inputs", "sha256": {p: sha256(p) for p in inputs}})
    from src import data
    base = read_jsonl("results/test/base-scores.jsonl")
    sealed = json.load(open(os.path.join(ROOT, "results/test-amendment-1/summary.json")))
    wice_labels = {}
    with open(os.path.join(data.WICE_DIR, "test.jsonl"), encoding="utf-8") as f:
        for i, line in enumerate(f):
            wice_labels[f"WiCE:test:{i}"] = json.loads(line)["label"]
    natural = [dict(b, kind="natural", orig_label=wice_labels.get(b["uid"])) for b in base if b["label"] == 0]
    result = {"n_boot": N_BOOT, "threshold": T, "inputs": {p: sha256(p) for p in inputs}, "seeds": {}}

    # 1. Accepted-only versus unfiltered constructions, per seed.
    for sd in SEEDS:
        A = [dict(s, kind="A") for s in read_jsonl(f"results/test/seeded-scores-s{sd}.jsonl")]
        R = [dict(s, kind="R") for s in read_jsonl(f"results/test-amendment-2/seeded-rejected-scores-s{sd}.jsonl")]
        rec = {"counts": {d: {"natural": sum(i["dataset"] == d for i in natural), "accepted_source_edits": sum(i["dataset"] == d for i in A),
                              "rejected_source_edits": sum(i["dataset"] == d for i in R),
                              "rejected_source_claims": len({i["source_uid"] for i in R if i["dataset"] == d})} for d in DATASETS}}
        if sd == 0:
            chk = Boot(natural + A, gap_columns(False))
            Sc = chk.resample(sd)
            mine = ci(combined_gap(chk, Sc, "accepted", "macro"))
            ref = sealed["seeds"]["0"]["gap_macro_ci95"]
            rec["sealed_reproduction_check"] = {"gap_macro_point": float(combined_gap(chk, chk.point(), "accepted", "macro")[0]),
                                                "sealed_gap_macro": sealed["seeds"]["0"]["gap_macro"],
                                                "gap_macro_ci95": mine, "sealed_gap_macro_ci95": ref,
                                                "max_abs_diff": max(abs(a - b) for a, b in zip(mine, ref))}
        bt = Boot(natural + A + R, gap_columns(True, by_type=True))
        S = bt.resample(sd)
        P = bt.point()
        per = {}
        for d in DATASETS:
            row = {}
            nat_p, _, _ = recalls(bt, P, d, "accepted")
            nat_b, _, _ = recalls(bt, S, d, "accepted")
            row["natural_recall"] = float(nat_p[0])
            row["natural_recall_ci95"] = ci(nat_b)
            gaps_b = {}
            for c in ("accepted", "rejected", "unfiltered"):
                _, sp, sn = recalls(bt, P, d, c)
                _, sb, _ = recalls(bt, S, d, c)
                row[f"{c}_seeded_n"] = float(sn[0])
                row[f"{c}_seeded_recall"] = float(sp[0])
                row[f"{c}_seeded_recall_ci95"] = ci(sb)
                row[f"{c}_gap"] = float(sp[0] - nat_p[0])
                gaps_b[c] = sb - nat_b
                row[f"{c}_gap_ci95"] = ci(gaps_b[c])
            row["unfiltered_minus_accepted_gap"] = row["unfiltered_gap"] - row["accepted_gap"]
            row["unfiltered_minus_accepted_gap_ci95"] = ci(gaps_b["unfiltered"] - gaps_b["accepted"])
            row["sign_kept_and_interval_excludes_0"] = bool(np.sign(row["unfiltered_gap"]) == np.sign(row["accepted_gap"])
                                                            and row["unfiltered_gap_ci95"][0] * row["unfiltered_gap_ci95"][1] > 0)
            per[d] = row
        rec["per_dataset"] = per
        comb = {}
        for c in ("accepted", "unfiltered"):
            for w in ("macro", "natural"):
                comb[f"{c}_{w}"] = float(combined_gap(bt, P, c, w)[0])
                comb[f"{c}_{w}_ci95"] = ci(combined_gap(bt, S, c, w))
        comb["unfiltered_minus_accepted_macro_ci95"] = ci(combined_gap(bt, S, "unfiltered", "macro") - combined_gap(bt, S, "accepted", "macro"))
        rec["combined"] = comb
        if sd == 0:
            wice = {}
            for lab in ("partially_supported", "not_supported"):
                n = bt.get(S, f"WiCE|nat_n|{lab}")
                k = bt.get(S, f"WiCE|nat_k|{lab}")
                n0, k0 = float(bt.get(P, f"WiCE|nat_n|{lab}")[0]), float(bt.get(P, f"WiCE|nat_k|{lab}")[0])
                entry = {"n": n0, "caught": k0, "recall": k0 / n0 if n0 else None, "wilson95": wilson(int(k0), int(n0)),
                         "recall_cluster_ci95": ci(div(k, n))}
                for c in ("accepted", "unfiltered"):
                    _, sp, _ = recalls(bt, P, "WiCE", c)
                    _, sb, _ = recalls(bt, S, "WiCE", c)
                    entry[f"{c}_gap"] = float(sp[0]) - entry["recall"]
                    entry[f"{c}_gap_ci95"] = ci(sb - div(k, n))
                wice[lab] = entry
            types = {}
            for d in DATASETS:
                types[d] = {}
                for t in TYPES:
                    e = {}
                    for c in ("accepted", "rejected", "unfiltered"):
                        nat_p, sp, sn = recalls(bt, P, d, c, edit=t)
                        nat_b, sb, _ = recalls(bt, S, d, c, edit=t)
                        n0 = int(sn[0])
                        k0 = int(round(float(sp[0]) * n0)) if n0 else 0
                        e[c] = {"n": n0, "recall": float(sp[0]) if n0 else None, "wilson95": wilson(k0, n0),
                                "gap": float(sp[0] - nat_p[0]) if n0 else None,
                                "gap_cluster_ci95": ci(sb - nat_b) if n0 >= 20 else None, "reported_alone": n0 >= 20}
                    types[d][t] = e
            rec["wice_by_natural_label"] = wice
            rec["recall_by_dataset_and_type"] = types
        # 3. Miss estimates per dataset, oracle-assisted (sealed definition) and observable-only.
        mb = Boot([dict(b, kind="base") for b in base] + A + R, miss_columns())
        MS, MP = mb.resample(sd), mb.point()
        miss = {}
        for c in ("accepted", "unfiltered"):
            for obs in (False, True):
                key = f"{'observable' if obs else 'oracle_assisted'}_{c}"
                block, tot_e, tot_t, tot_eb, tot_tb = {}, 0.0, 0.0, 0.0, 0.0
                for d in DATASETS:
                    ep, tp = miss_estimates(mb, MP, d, c, obs)
                    eb, tb = miss_estimates(mb, MS, d, c, obs)
                    block[d] = {"estimated": float(ep[0]), "true": float(tp[0]), "ratio": float(div(ep, tp)[0]), "ratio_ci95": ci(div(eb, tb))}
                    tot_e, tot_t, tot_eb, tot_tb = tot_e + ep, tot_t + tp, tot_eb + eb, tot_tb + tb
                block["total"] = {"estimated": float(tot_e[0]), "true": float(tot_t[0]), "ratio": float(div(tot_e, tot_t)[0]),
                                  "ratio_ci95": ci(div(tot_eb, tot_tb))}
                miss[key] = block
        if sd == 0:
            miss["sealed_check"] = {"sealed_mills": sealed["seeds"]["0"]["misses"]["mills"],
                                    "sealed_mills_ratio_ci95": sealed["seeds"]["0"]["misses"]["mills_ratio_ci95"],
                                    "here_total": miss["oracle_assisted_accepted"]["total"]["estimated"],
                                    "here_ratio_ci95": miss["oracle_assisted_accepted"]["total"]["ratio_ci95"]}
        rec["misses"] = miss
        result["seeds"][str(sd)] = rec
        append_progress(prog, {"stage": f"seed-{sd}", "seconds": round(time.time() - t_start, 1)})

    spread = {}
    for c in ("accepted", "unfiltered"):
        g = [result["seeds"][str(s)]["combined"][f"{c}_macro"] for s in SEEDS]
        spread[c] = {"macro_gaps": g, "min": min(g), "max": max(g)}
        for d in DATASETS:
            gd = [result["seeds"][str(s)]["per_dataset"][d][f"{c}_gap"] for s in SEEDS]
            spread[c][d] = {"min": min(gd), "max": max(gd)}
    result["seed_spread"] = spread

    # 2. Judge re-marking against the earlier AI audit.
    judge = {r["uid"]: r for r in read_jsonl("results/test-amendment-2/judge-marks.jsonl")}
    earlier = {r["uid"]: r for r in read_jsonl("private/audit-sheet-marked.jsonl")}
    both = [u for u in earlier if u in judge and judge[u]["parse_ok"]]
    a = [bool(earlier[u]["valid_error"]) for u in both]
    b = [bool(judge[u]["valid_error"]) for u in both]
    rng = np.random.default_rng(0)
    kb = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(both), len(both))
        kb.append(kappa([a[i] for i in idx], [b[i] for i in idx]))
    jt = {}
    for t in TYPES:
        us = [u for u in both if earlier[u]["edit"] == t]
        kj = sum(judge[u]["valid_error"] for u in us)
        ke = sum(bool(earlier[u]["valid_error"]) for u in us)
        jt[t] = {"n": len(us), "judge_valid": kj, "judge_share": kj / len(us) if us else None, "judge_wilson95": wilson(kj, len(us)),
                 "earlier_valid": ke, "agree": sum(bool(earlier[u]["valid_error"]) == judge[u]["valid_error"] for u in us),
                 "earlier_valid_judge_invalid": sum(bool(earlier[u]["valid_error"]) and not judge[u]["valid_error"] for u in us),
                 "earlier_invalid_judge_valid": sum((not earlier[u]["valid_error"]) and judge[u]["valid_error"] for u in us)}
    dropped = [t for t, v in jt.items() if v["judge_share"] is not None and v["judge_share"] < VALIDITY_FLOOR]
    A0 = [dict(s, kind="A") for s in read_jsonl("results/test/seeded-scores-s0.jsonl") if s["edit"] not in dropped]
    sb = Boot(natural + A0, gap_columns(False))
    SS = sb.resample(0)
    judge_block = {"n_sheet": len(earlier), "n_judged": len(judge), "parse_failures": sum(not r["parse_ok"] for r in judge.values()),
                   "doc_truncated": sum(bool(r.get("doc_truncated")) for r in judge.values()),
                   "max_prompt_tokens": max((r.get("prompt_tokens") or 0) for r in judge.values()),
                   "n_compared": len(both), "agree": sum(x == y for x, y in zip(a, b)),
                   "kappa": kappa(a, b), "kappa_ci95_edit_resampling": ci(kb), "by_type": jt,
                   "dropped_under_judge_marks": dropped,
                   "gap_macro_without_judge_dropped": float(combined_gap(sb, sb.point(), "accepted", "macro")[0]),
                   "gap_macro_without_judge_dropped_ci95": ci(combined_gap(sb, SS, "accepted", "macro")),
                   "note": "both markers are AI models; neither is the sealed human reader"}
    result["judge"] = judge_block

    # 5. AggreFact-CNN row count (559 here, 558 in LLM-AggreFact).
    rows = []
    with open(data.AGGREFACT_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames
        for i, row in enumerate(reader):
            if row["origin"] == "cnndm" and row["cut"] == "test":
                rows.append((i, row))
    pair = Counter((r["doc"], r["summary"]) for _, r in rows)
    triple = Counter((r["doc"], r["summary"], r["label"]) for _, r in rows)
    dup_pairs = [[f"AggreFact-CNN:test:{i}" for i, r in rows if (r["doc"], r["summary"]) == k] for k, c in pair.items() if c > 1]
    empty = [f"AggreFact-CNN:test:{i}" for i, r in rows if not r["summary"].strip() or not r["doc"].strip()]
    by_model = Counter(r.get("model_name", "") for _, r in rows)
    cnn = [x for x in base if x["dataset"] == "AggreFact-CNN"]
    lab = np.array([x["label"] for x in cnn])
    pred = np.array([0 if caught(x["score"]) else 1 for x in cnn])

    def bacc(m):
        lb, pr = lab[m], pred[m]
        return 0.5 * ((pr[lb == 1] == 1).mean() + (pr[lb == 0] == 0).mean())

    loo = [bacc(np.arange(len(cnn)) != j) for j in range(len(cnn))]
    result["cnn_row_count"] = {"csv_columns": header, "rows": len(rows), "distinct_doc_summary_pairs": len(pair),
                               "distinct_doc_summary_label": len(triple), "duplicate_doc_summary_groups": dup_pairs,
                               "empty_text_rows": empty, "rows_by_model_name": dict(by_model) if any(by_model) else None,
                               "bacc_all_rows": float(bacc(np.ones(len(cnn), bool))),
                               "bacc_leave_one_out_min": float(min(loo)), "bacc_leave_one_out_max": float(max(loo))}
    with open_new(target) as f:
        json.dump(plain(result), f, indent=1)
    append_progress(prog, {"stage": "done", "seconds": round(time.time() - t_start, 1)})
    s0 = result["seeds"]["0"]
    print(json.dumps(plain({"check": s0["sealed_reproduction_check"], "per_dataset": {d: {k: s0["per_dataset"][d][k] for k in
          ("accepted_gap", "accepted_gap_ci95", "unfiltered_gap", "unfiltered_gap_ci95")} for d in DATASETS},
          "combined": s0["combined"], "judge_agree": judge_block["agree"], "kappa": judge_block["kappa"]}), indent=1))


if __name__ == "__main__":
    main()
