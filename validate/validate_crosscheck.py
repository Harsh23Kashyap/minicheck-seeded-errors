"""Second validation record for the sealed test run and its AMENDMENT-1 analysis.

Covers the checks results/extension-validation.json left open or did not cover: scikit-learn's
balanced_accuracy_score, recall_score and confusion_matrix against every reported BAcc and recall;
the upstream MiniCheck Inferencer re-scoring (validate/upstream_rescore.py) against the first-run
scores at PROTOCOL.md's 1e-3 tolerance; a stratified document-cluster bootstrap of its own
(multinomial cluster weights, 10,000 resamples) for every edit seed, giving the secondary-7
per-dataset gap intervals and checking every interval and bootstrap SD the summary reports; the
audit-sheet draw, the audit validity counts and the entity-free sensitivity gap; and agreement of
counts across files.

Written from PROTOCOL.md, the paper's metric and the raw outputs only. It imports nothing from src/
or scripts/ and shares no code with validate/validate_extension.py. Run it with
environment/.venv-validate/bin/python (scikit-learn 1.7.2, environment/validate/uv.lock).

Usage (package root): validate/validate_crosscheck.py [--out results/crosscheck-validation.json] [--n-boot 10000]
"""
import argparse
import copy
import csv
import hashlib
import json
import math
import os
import random
import sys

import numpy as np
import sklearn
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, recall_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = "../../cache"
AGGRE = os.path.join(CACHE, "src/Liyan06__AggreFact/data/aggre_fact_sota.csv")
WICE = os.path.join(CACHE, "src/ryokamoi__wice/data/entailment_retrieval/claim/test.jsonl")
SOURCE_SHA = {AGGRE: "41084544be2303909cedd0fbea40f7322d5ac058d699179a6d80d43d76e5aba4",
              WICE: "4c91b9e9590cfcd8f8a0f7288b5ff315af8ade946d7bf26f50fbd671bb86dbe8"}
DATASETS = ("AggreFact-CNN", "AggreFact-XSum", "WiCE")
TYPES = ("number", "date", "entity", "negation")
SEEDS = (0, 1, 2, 3, 4)
SPLIT_SIZES = {"AggreFact-CNN": 559, "AggreFact-XSum": 558, "WiCE": 358}
NATURAL = {"AggreFact-CNN": 57, "AggreFact-XSum": 273, "WiCE": 247}
REPORTED = {"AggreFact-CNN": 69.9, "AggreFact-XSum": 74.3, "WiCE": 72.2}
REPORTED_MEAN, TOL_EACH, TOL_MEAN = 72.1, 2.0, 1.5
UPSTREAM_COMMIT = "b58b9fa69acbd1015ec970fa65dd752413a053d2"
MODEL_SHA256 = "bd72a771027ea375c6a47002fe1cb1c8b64120217b493f45db3003c03f24883e"
SAMPLE_SEED, PER_DATASET, PER_EDIT, N_NEAR = 3840, {"AggreFact-CNN": 17, "AggreFact-XSum": 17, "WiCE": 16}, \
    {"number": 13, "date": 12, "entity": 13, "negation": 12}, 10
XCHECK_PLAN = [("base-random", "mps"), ("seeded-random", "mps"), ("base-near", "mps"), ("seeded-near", "mps"), ("base-random", "cpu")]
AUDIT_SEED, AUDIT_PER_TYPE, VALIDITY_FLOOR = 20261209, 50, 0.80
XCHECK_TOL = 1e-3     # PROTOCOL.md, Validation scope
EXACT = 1e-9
CI_TOL = 0.01         # interval ends from a different random stream: within 1 point
RATIO_TOL = 0.05      # miss-ratio interval ends
SD_TOL = 0.002        # bootstrap standard deviations
WILSON_TOL = 1e-6     # reported ends use z = 1.959964
BOOT_SEED = 3840
Z = 1.959963984540054


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def read_json(path):
    with open(path) as f:
        return json.load(f)


def cohort():
    """Test rows in source order from the public files (csv module here; the first validator used pandas)."""
    rows = []
    with open(AGGRE, newline="", encoding="utf-8") as f:
        recs = list(csv.DictReader(f))
    for origin, name in (("cnndm", "AggreFact-CNN"), ("xsum", "AggreFact-XSum")):
        for i, row in enumerate(recs):
            if row["cut"] == "test" and row["origin"] == origin:
                rows.append({"uid": f"{name}:test:{i}", "dataset": name, "label": int(row["label"]),
                             "cluster": hashlib.sha1(row["doc"].encode("utf-8")).hexdigest()[:16]})
    with open(WICE, encoding="utf-8") as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            doc = "\n".join(row["evidence"])
            rows.append({"uid": f"WiCE:test:{i}", "dataset": "WiCE", "label": int(row["label"] == "supported"),
                         "cluster": hashlib.sha1(doc.encode("utf-8")).hexdigest()[:16]})
    return rows


def acc(score):
    return score > 0.5


def wilson(k, n):
    p = k / n
    den = 1 + Z * Z / n
    mid = (p + Z * Z / (2 * n)) / den
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / den
    return [mid - half, mid + half]


def ci95(x):
    x = x[np.isfinite(x)]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


class Checks:
    def __init__(self):
        self.items = []

    def add(self, name, ok, detail=""):
        self.items.append({"name": name, "ok": bool(ok), "detail": detail})

    def close(self, name, a, b, tol=EXACT):
        ok = isinstance(a, (int, float)) and isinstance(b, (int, float)) and abs(a - b) <= tol
        self.add(name, ok, f"recomputed {a!r}, reported {b!r}, tolerance {tol}")

    def pair(self, name, a, b, tol):
        ok = isinstance(b, (list, tuple)) and len(b) == 2 and all(isinstance(v, (int, float)) for v in b) \
            and all(abs(x - y) <= tol for x, y in zip(a, b))
        self.add(name, ok, f"recomputed {a!r}, reported {b!r}, tolerance {tol}")


def point(base, seeded, drop=()):
    """Point values for one edit seed, from scikit-learn wherever it has the metric."""
    seeded = [r for r in seeded if r["edit"] not in drop]
    per = {}
    for d in DATASETS:
        b = [r for r in base if r["dataset"] == d]
        y, p = [r["label"] for r in b], [int(acc(r["score"])) for r in b]
        tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, p, labels=[0, 1]).ravel())
        sd = [r for r in seeded if r["dataset"] == d]
        sp = [int(acc(r["score"])) for r in sd]
        nat_rec = float(recall_score(y, p, pos_label=0, zero_division=np.nan))
        sd_rec = float(recall_score([0] * len(sd), sp, pos_label=0, zero_division=np.nan)) if sd else float("nan")
        per[d] = {"n": len(b), "n_unsupported": tn + fp, "bacc": float(balanced_accuracy_score(y, p)),
                  "confusion": {"tp": tp, "fn": fn, "fp": fp, "tn": tn},
                  "supported_rejection_rate": fn / (tp + fn),
                  "natural_recall": nat_rec, "natural_caught": tn, "seeded_n": len(sd), "seeded_caught": len(sd) - sum(sp),
                  "seeded_recall": sd_rec, "gap": sd_rec - nat_rec, "true_misses": fp,
                  "mills_estimated_misses": tn / sd_rec - tn,
                  "probability_estimated_misses": sum(1 - r["score"] for r in b if acc(r["score"]))}
        per[d]["natural_recall_wilson"] = wilson(tn, tn + fp)
        per[d]["seeded_recall_wilson"] = wilson(per[d]["seeded_caught"], len(sd)) if sd else None
    types = {}
    for t in TYPES:
        rows = [r for r in seeded if r["edit"] == t]
        if rows:
            k = sum(not acc(r["score"]) for r in rows)
            types[t] = {"n": len(rows), "recall": float(recall_score([0] * len(rows), [int(acc(r["score"])) for r in rows], pos_label=0)),
                        "caught": k, "wilson": wilson(k, len(rows))}
    nat_total = sum(per[d]["n_unsupported"] for d in DATASETS)
    true = sum(per[d]["true_misses"] for d in DATASETS)
    mills = sum(per[d]["mills_estimated_misses"] for d in DATASETS)
    prob = sum(per[d]["probability_estimated_misses"] for d in DATASETS)
    return {"datasets": per, "types": types,
            "gap_macro": sum(per[d]["gap"] for d in DATASETS) / len(DATASETS),
            "gap_natural": sum(per[d]["gap"] * per[d]["n_unsupported"] for d in DATASETS) / nat_total,
            "misses": {"true": true, "mills": mills, "probability": prob, "mills_ratio": mills / true, "probability_ratio": prob / true},
            "avg_bacc": sum(per[d]["bacc"] for d in DATASETS) / len(DATASETS)}


def cluster_weights(base, n_boot, seed):
    """Multinomial document weights per dataset: each resample draws k documents of k with replacement."""
    rng = np.random.default_rng(seed)
    out = {}
    for d in DATASETS:
        clusters = sorted({r["cluster"] for r in base if r["dataset"] == d})
        k = len(clusters)
        out[d] = {"index": {c: i for i, c in enumerate(clusters)},
                  "w": rng.multinomial(k, np.full(k, 1.0 / k), size=n_boot).astype(np.float64)}
    return out


def boot(base, seeded, W, drop=()):
    """Bootstrap distributions for one edit seed; returns intervals and standard deviations."""
    seeded = [r for r in seeded if r["edit"] not in drop]
    gaps, natn, bacc = {}, {}, {}
    true = mills = prob = 0.0
    for d in DATASETS:
        idx, w = W[d]["index"], W[d]["w"]
        k = w.shape[1]

        def wsum(rows, value):
            v = np.zeros(k)
            for r in rows:
                j = idx.get(r["cluster"])
                if j is not None:
                    v[j] += value(r)
            return (w * v).sum(axis=1)   # elementwise, not matmul (Accelerate raises spurious FP warnings on matmul)
        b = [r for r in base if r["dataset"] == d]
        pos, neg = [r for r in b if r["label"] == 1], [r for r in b if r["label"] == 0]
        sd = [r for r in seeded if r["dataset"] == d]
        one, caught = (lambda r: 1.0), (lambda r: float(not acc(r["score"])))
        pn, pa = wsum(pos, one), wsum(pos, lambda r: float(acc(r["score"])))
        nn, nc = wsum(neg, one), wsum(neg, caught)
        sn, sc = wsum(sd, one), wsum(sd, caught)
        ap = wsum(b, lambda r: (1 - r["score"]) if acc(r["score"]) else 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            sr = sc / sn
            gaps[d] = sr - nc / nn
            bacc[d] = (pa / pn + nc / nn) / 2
            mills = mills + nc / sr - nc
        natn[d] = nn
        true = true + nn - nc
        prob = prob + ap
    macro = sum(gaps[d] for d in DATASETS) / len(DATASETS)
    weighted = sum(gaps[d] * natn[d] for d in DATASETS) / sum(natn[d] for d in DATASETS)
    with np.errstate(invalid="ignore", divide="ignore"):
        mr, pr = mills / true, prob / true
    return {"gap_macro_ci95": ci95(macro), "gap_macro_sd": float(np.nanstd(macro)),
            "gap_natural_ci95": ci95(weighted), "gap_natural_sd": float(np.nanstd(weighted)),
            "per_dataset_gap_ci95": {d: ci95(gaps[d]) for d in DATASETS},
            "bacc_ci95": {d: ci95(bacc[d]) for d in DATASETS},
            "mills_ratio_ci95": ci95(mr), "probability_ratio_ci95": ci95(pr)}


def decision(gap, ci):
    lo, hi = ci
    excl = lo > 0 or hi < 0
    if gap >= 0.10 and excl:
        return "supported"
    if gap <= -0.10 and excl:
        return "reversed"
    if excl:
        return "smaller effect, predicted direction" if gap > 0 else "smaller effect, opposite direction"
    return "inconclusive"


def redraw_samples(cohort_rows, base, seeded0):
    rng = random.Random(SAMPLE_SEED)
    s = {"base-random": [], "seeded-random": []}
    for d, k in PER_DATASET.items():
        s["base-random"] += rng.sample(sorted(r["uid"] for r in cohort_rows if r["dataset"] == d), k)
    for e, k in PER_EDIT.items():
        s["seeded-random"] += rng.sample(sorted(r["uid"] for r in seeded0 if r["edit"] == e), k)
    taken = set(s["base-random"])
    s["base-near"] = [r["uid"] for r in sorted(base, key=lambda r: abs(r["score"] - 0.5)) if r["uid"] not in taken][:N_NEAR]
    taken = set(s["seeded-random"])
    s["seeded-near"] = [r["uid"] for r in sorted(seeded0, key=lambda r: abs(r["score"] - 0.5)) if r["uid"] not in taken][:N_NEAR]
    return s


def audit_draw(seeded0):
    rng = random.Random(AUDIT_SEED)
    out = []
    for kind in TYPES:
        pool = [r["uid"] for r in seeded0 if r["edit"] == kind]
        out += rng.sample(pool, min(AUDIT_PER_TYPE, len(pool)))
    return out


def substantive(st, n_boot, keep=None):
    """Every check that does not rely on file hashes; the corruption tests run these alone."""
    c = Checks()
    cohort_rows, base, seeded, summary, repro = st["cohort"], st["base"], st["seeded"], st["summary"], st["repro"]

    # cohort, identities and splits
    c.add("base uids, order, datasets, labels and clusters equal the public test splits (csv reader)",
          [(r["uid"], r["dataset"], r["label"], r["cluster"]) for r in base] ==
          [(r["uid"], r["dataset"], r["label"], r["cluster"]) for r in cohort_rows], f"{len(base)} rows against {len(cohort_rows)}")
    c.add("split sizes 559 / 558 / 358", {d: sum(r["dataset"] == d for r in base) for d in DATASETS} == SPLIT_SIZES)
    c.add("natural errors 57 / 273 / 247", {d: sum(r["dataset"] == d and r["label"] == 0 for r in base) for d in DATASETS} == NATURAL)
    by_uid = {r["uid"]: r for r in base}
    for sd in SEEDS:
        rows = seeded[sd]
        c.add(f"s{sd}: every seeded cluster is its source's cluster and every source an accepted supported claim",
              all(r["source_uid"] in by_uid and by_uid[r["source_uid"]]["label"] == 1 and acc(by_uid[r["source_uid"]]["score"])
                  and r["cluster"] == by_uid[r["source_uid"]]["cluster"] and r["dataset"] == by_uid[r["source_uid"]]["dataset"]
                  and r["label"] == 0 and r["edit"] in TYPES for r in rows))

    # every summary value of every seed: scikit-learn point values, own bootstrap intervals and SDs
    W = cluster_weights(base, n_boot, BOOT_SEED)
    out = {"seeds": {}}
    for sd in SEEDS:
        pt, bs, rep = point(base, seeded[sd]), boot(base, seeded[sd], W), summary["seeds"].get(str(sd), {})
        out["seeds"][sd] = (pt, bs)
        for d in DATASETS:
            r, q = rep.get("datasets", {}).get(d, {}), pt["datasets"][d]
            for key in ("n", "n_unsupported", "seeded_n", "true_misses"):
                c.add(f"s{sd}: {d} {key}", q[key] == r.get(key), f"recomputed {q[key]}, reported {r.get(key)}")
            for key in ("bacc", "natural_recall", "seeded_recall", "mills_estimated_misses", "probability_estimated_misses"):
                c.close(f"s{sd}: {d} {key} (scikit-learn where it applies)", q[key], r.get(key))
            for key in ("natural_recall_wilson", "seeded_recall_wilson"):
                c.pair(f"s{sd}: {d} {key}", q[key], r.get(key), WILSON_TOL)
            c.pair(f"s{sd}: {d} bacc_ci95 against own bootstrap", bs["bacc_ci95"][d], r.get("bacc_ci95"), CI_TOL)
        for t in TYPES:
            r, q = rep.get("types", {}).get(t, {}), pt["types"].get(t, {"n": 0, "recall": None, "wilson": [None, None]})
            c.add(f"s{sd}: type {t} n and reported flag (n at least 20)", q["n"] == r.get("n") and (q["n"] >= 20) == r.get("reported"))
            c.close(f"s{sd}: type {t} recall", q["recall"], r.get("recall"))
            c.pair(f"s{sd}: type {t} Wilson", q["wilson"], r.get("wilson"), WILSON_TOL)
        c.close(f"s{sd}: gap_macro", pt["gap_macro"], rep.get("gap_macro"))
        c.close(f"s{sd}: gap_natural", pt["gap_natural"], rep.get("gap_natural"))
        c.add(f"s{sd}: primary gap is the macro gap", rep.get("primary_gap_weighting") == "macro" and rep.get("primary_gap") == rep.get("gap_macro")
              and rep.get("primary_gap_ci95") == rep.get("gap_macro_ci95") and rep.get("primary_gap_boot_sd") == rep.get("gap_macro_boot_sd"))
        c.pair(f"s{sd}: gap_macro_ci95 against own bootstrap", bs["gap_macro_ci95"], rep.get("gap_macro_ci95"), CI_TOL)
        c.pair(f"s{sd}: gap_natural_ci95 against own bootstrap", bs["gap_natural_ci95"], rep.get("gap_natural_ci95"), CI_TOL)
        c.close(f"s{sd}: gap_macro_boot_sd against own bootstrap", bs["gap_macro_sd"], rep.get("gap_macro_boot_sd"), SD_TOL)
        c.close(f"s{sd}: gap_natural_boot_sd against own bootstrap", bs["gap_natural_sd"], rep.get("gap_natural_boot_sd"), SD_TOL)
        m = rep.get("misses", {})
        c.add(f"s{sd}: true misses", pt["misses"]["true"] == m.get("true"), f"{pt['misses']['true']} vs {m.get('true')}")
        for key in ("mills", "probability", "mills_ratio", "probability_ratio"):
            c.close(f"s{sd}: misses {key}", pt["misses"][key], m.get(key))
        for key in ("mills_ratio_ci95", "probability_ratio_ci95"):
            c.pair(f"s{sd}: misses {key} against own bootstrap", bs[key], m.get(key), RATIO_TOL)
        c.close(f"s{sd}: avg_bacc", pt["avg_bacc"], rep.get("avg_bacc"))
        c.add(f"s{sd}: decision rule from own interval equals the one from the reported interval",
              decision(pt["gap_macro"], bs["gap_macro_ci95"]) == decision(rep.get("primary_gap", 0), rep.get("primary_gap_ci95", [0, 0])))
    gaps = [out["seeds"][s][0]["gap_macro"] for s in SEEDS]
    sp = summary.get("seed_spread", {})
    c.add("primary seed is 0", summary.get("primary_seed") == 0)
    c.pair("seed spread min and max", [min(gaps), max(gaps)], [sp.get("min"), sp.get("max")], EXACT)
    c.close("seed spread mean", sum(gaps) / len(gaps), sp.get("mean"))
    c.add("seed spread entries", isinstance(sp.get("gaps"), list) and len(sp["gaps"]) == 5 and all(abs(a - b) <= EXACT for a, b in zip(gaps, sp["gaps"])))
    first = out["seeds"][0][0]
    for d in DATASETS:
        ours, r = 100 * first["datasets"][d]["bacc"], repro.get(d, {})
        c.add(f"reproduction {d}: ours, reported, diff and within flag",
              r.get("ours") == round(ours, 2) and r.get("reported") == REPORTED[d] and r.get("diff") == round(ours - REPORTED[d], 2)
              and r.get("within") == (abs(ours - REPORTED[d]) <= TOL_EACH), f"{ours:.4f}: {r}")
    mean, r = 100 * first["avg_bacc"], repro.get("mean", {})
    c.add("reproduction mean: ours, reported, diff and within flag",
          r.get("ours") == round(mean, 2) and r.get("reported") == REPORTED_MEAN and r.get("diff") == round(mean - REPORTED_MEAN, 2)
          and r.get("within") == (abs(mean - REPORTED_MEAN) <= TOL_MEAN), f"{mean:.4f}: {r}")

    # upstream Inferencer re-scoring
    run, up = st["xrun"], st["xup"]
    first_scores = {r["uid"]: r for r in base}
    first_scores.update({r["uid"]: r for r in seeded[0]})
    c.add("upstream: clone commit, model hash and Inferencer settings",
          run.get("upstream", {}).get("commit") == UPSTREAM_COMMIT and run.get("model_safetensors_sha256") == MODEL_SHA256
          and (run.get("chunk_size"), run.get("batch_size"), run.get("max_model_len")) == (500, 16, 2048))
    exp = redraw_samples(cohort_rows, base, seeded[0])
    c.add("upstream: samples redrawn from seed 3840 equal the scored samples",
          all(exp[k] == run.get("samples", {}).get(k) for k in exp), json.dumps({k: len(v) for k, v in exp.items()}))
    xsum = {}
    for name, dev in XCHECK_PLAN:
        rows = [r for r in up if r["sample"] == name and r["device"] == dev]
        c.add(f"upstream {name}@{dev}: rows are the sample, in order", [r["uid"] for r in rows] == exp[name], f"{len(rows)} rows")
        diffs = [abs(r["score"] - first_scores[r["uid"]]["score"]) if r["uid"] in first_scores else float("inf") for r in rows]
        worst = max(diffs) if diffs else float("inf")
        c.add(f"upstream {name}@{dev}: every score within {XCHECK_TOL} of the first run", worst <= XCHECK_TOL, f"max abs difference {worst:.3e}")
        c.add(f"upstream {name}@{dev}: chunk counts equal the first run",
              all(r["uid"] in first_scores and r["n_chunks"] == first_scores[r["uid"]]["n_chunks"] == len(r["chunk_probs"]) for r in rows))
        c.add(f"upstream {name}@{dev}: accept or reject decision equal to the first run",
              all(r["uid"] in first_scores and acc(r["score"]) == acc(first_scores[r["uid"]]["score"]) for r in rows))
        c.add(f"upstream {name}@{dev}: score is the maximum over chunks", all(abs(r["score"] - max(r["chunk_probs"])) <= EXACT for r in rows))
        xsum[f"{name}@{dev}"] = {"n": len(rows), "max_abs_diff": worst, "decisions_equal": sum(
            r["uid"] in first_scores and acc(r["score"]) == acc(first_scores[r["uid"]]["score"]) for r in rows)}
    mps = {r["uid"]: r["score"] for r in up if r["sample"] == "base-random" and r["device"] == "mps"}
    cpu = {r["uid"]: r["score"] for r in up if r["sample"] == "base-random" and r["device"] == "cpu"}
    dev_diff = max((abs(mps[u] - cpu[u]) for u in mps if u in cpu), default=float("inf"))
    c.add("upstream: CPU and MPS scores agree within 1e-3", set(mps) == set(cpu) and dev_diff <= XCHECK_TOL, f"max abs difference {dev_diff:.3e}")
    out["xcheck"], out["device_diff"] = xsum, dev_diff

    # audit sheet, validity and the sensitivity analysis (secondary 4)
    sheet, marked, sens = st["sheet"], st["marked"], st["sens"]
    c.add("audit sheet: 200 rows, 50 per edit type", len(sheet) == 200 and all(sum(r["edit"] == t for r in sheet) == AUDIT_PER_TYPE for t in TYPES))
    c.add("audit sheet: unmarked copy carries no marks", all(r.get("valid_error") is None for r in sheet))
    c.add("audit sheet: marked copy has the same uids and edit types in the same order",
          [(r["uid"], r["edit"]) for r in marked] == [(r["uid"], r["edit"]) for r in sheet])
    c.add("audit sheet: every mark and borderline flag is a boolean",
          all(isinstance(r.get("valid_error"), bool) and isinstance(r.get("borderline"), bool) for r in marked))
    c.add("audit sheet: draw reproduced from seed 20261209 over the seed-0 edits in file order", audit_draw(seeded[0]) == [r["uid"] for r in sheet])
    validity = {}
    for t in TYPES:
        rows = [r for r in marked if r["edit"] == t]
        k = sum(r["valid_error"] is True for r in rows)
        bv = sum(r["borderline"] is True and r["valid_error"] is True for r in rows)
        bi = sum(r["borderline"] is True and r["valid_error"] is False for r in rows)
        n = len(rows)
        validity[t] = {"n": n, "valid": k, "share": k / n if n else float("nan"), "wilson95": wilson(k, n) if n else [None, None],
                       "borderline_valid": bv, "borderline_invalid": bi}
        r = sens.get("validity", {}).get(t, {})
        c.add(f"audit {t}: n, valid and borderline counts", (n, k, bv, bi) == (r.get("n"), r.get("valid"), r.get("borderline_valid"), r.get("borderline_invalid")),
              f"recomputed {(n, k, bv, bi)}")
        if n:
            c.close(f"audit {t}: share", k / n, r.get("share"))
            c.pair(f"audit {t}: Wilson 95%", validity[t]["wilson95"], r.get("wilson95"), WILSON_TOL)
            c.pair(f"audit {t}: share range if borderline marks flip", [(k - bv) / n, (k + bi) / n], r.get("share_range_if_borderline_flipped"), EXACT)
    dropped = [t for t in TYPES if validity[t]["n"] and validity[t]["share"] < VALIDITY_FLOOR]
    c.add("audit: types below 80% validity", dropped == sens.get("dropped"), f"recomputed {dropped}, reported {sens.get('dropped')}")
    ef_pt, ef_bs = point(base, seeded[0], drop=dropped), boot(base, seeded[0], W, drop=dropped)
    c.close("sensitivity: macro gap without dropped types", ef_pt["gap_macro"], sens.get("gap_macro_without_dropped"))
    c.close("sensitivity: natural-count-weighted gap without dropped types", ef_pt["gap_natural"], sens.get("gap_natural_without_dropped"))
    c.pair("sensitivity: macro interval against own bootstrap", ef_bs["gap_macro_ci95"], sens.get("gap_macro_without_dropped_ci95"), CI_TOL)
    c.pair("sensitivity: weighted interval against own bootstrap", ef_bs["gap_natural_ci95"], sens.get("gap_natural_without_dropped_ci95"), CI_TOL)
    for d in DATASETS:
        r, q = sens.get("per_dataset_without_dropped", {}).get(d, {}), ef_pt["datasets"][d]
        c.add(f"sensitivity {d}: natural and seeded counts", (q["n_unsupported"], q["seeded_n"]) == (r.get("natural_n"), r.get("seeded_n")))
        c.close(f"sensitivity {d}: gap", q["gap"], r.get("gap"))
    out["validity"], out["dropped"], out["entity_free"] = validity, dropped, (ef_pt, ef_bs)

    # cross-file counts
    for sd in SEEDS:
        pt = out["seeds"][sd][0]
        c.add(f"s{sd}: seeded rows = sum of per-dataset counts = sum of per-type counts",
              len(seeded[sd]) == sum(pt["datasets"][d]["seeded_n"] for d in DATASETS) == sum(v["n"] for v in pt["types"].values()))
    ev = st["ev"]["recomputed"]
    c.close("first validator: same primary gap", out["seeds"][0][0]["gap_macro"], ev.get("primary_endpoint"))
    c.close("first validator: same weighted gap", out["seeds"][0][0]["gap_natural"], ev.get("gap_natural_weighted"))
    c.add("first validator: same true misses", out["seeds"][0][0]["misses"]["true"] == ev.get("misses", {}).get("true"))
    for d in DATASETS:
        e, q = ev.get("per_dataset", {}).get(d, {}), out["seeds"][0][0]["datasets"][d]
        c.add(f"first validator {d}: same natural and seeded counts", (e.get("natural_n"), e.get("seeded_n")) == (q["n_unsupported"], q["seeded_n"]))
        c.close(f"first validator {d}: same gap", q["gap"], e.get("gap"))
        c.pair(f"first validator {d}: gap interval within 1 point (different random streams)",
               out["seeds"][0][1]["per_dataset_gap_ci95"][d], e.get("gap_ci95"), CI_TOL)
    return (c.items, out) if keep is None else c.items


def corruption_suite(st, n_boot):
    tests = []

    def run(name, mutate):
        s = copy.deepcopy(st)
        mutate(s)
        failed = [i["name"] for i in substantive(s, n_boot, keep=True) if not i["ok"]]
        tests.append({"name": name, "rejected": bool(failed), "n_failed": len(failed), "failed_checks": failed[:6]})

    base = st["base"]
    caught_nat = next(i for i, r in enumerate(base) if r["label"] == 0 and not acc(r["score"]))
    up_idx = next(i for i, r in enumerate(st["xup"]) if r["sample"] == "seeded-random" and abs(r["score"] - 0.5) > 0.01)
    up_uid = st["xup"][up_idx]["uid"]
    s0_idx = next(i for i, r in enumerate(st["seeded"][0]) if r["uid"] == up_uid)
    num_idx = next(i for i, r in enumerate(st["seeded"][0]) if r["edit"] == "number")
    ent_idx = next(i for i, r in enumerate(st["marked"]) if r["edit"] == "entity" and r["valid_error"] is False)
    other = next(r["uid"] for r in st["cohort"] if r["dataset"] == "WiCE" and r["uid"] not in st["xrun"]["samples"]["base-random"])
    wice = next(i for i, r in enumerate(base) if r["dataset"] == "WiCE")

    def swap(rows, i, j):
        rows[i], rows[j] = rows[j], rows[i]
    run("reorder: swap two base rows", lambda s: swap(s["base"], 3, 4))
    run("score change: a caught natural error moved above 0.5", lambda s: s["base"][caught_nat].update(score=0.9))
    run("score change: one upstream score plus 0.002", lambda s: s["xup"][up_idx].update(score=s["xup"][up_idx]["score"] + 0.002,
                                                                                    chunk_probs=[p + 0.002 for p in s["xup"][up_idx]["chunk_probs"]]))
    run("score change: a cross-checked first-run seeded score plus 0.002 (no threshold crossing)",
        lambda s: s["seeded"][0][s0_idx].update(score=s["seeded"][0][s0_idx]["score"] + 0.002))
    run("membership change: drop one upstream row", lambda s: s["xup"].pop(5))
    run("membership change: one seed-0 number edit relabelled as a date edit", lambda s: s["seeded"][0][num_idx].update(edit="date"))
    run("membership change: drop one seed-3 edit", lambda s: s["seeded"][3].pop(20))
    run("label flip: one base label 0 to 1", lambda s: s["base"][caught_nat].update(label=1))
    run("audit mark flip: an invalid entity edit marked valid", lambda s: s["marked"][ent_idx].update(valid_error=True))
    run("split change: a CNN row tagged as XSum", lambda s: s["base"][0].update(dataset="AggreFact-XSum"))
    run("cluster change: a WiCE row moved to another document",
        lambda s: s["base"][wice].update(cluster=s["base"][wice + 1]["cluster"]))
    run("summary change: seed-3 macro interval upper end plus 0.02",
        lambda s: s["summary"]["seeds"]["3"]["gap_macro_ci95"].__setitem__(1, s["summary"]["seeds"]["3"]["gap_macro_ci95"][1] + 0.02))
    run("summary change: AggreFact-XSum BAcc interval lower end minus 0.02",
        lambda s: s["summary"]["seeds"]["0"]["datasets"]["AggreFact-XSum"]["bacc_ci95"].__setitem__(0, s["summary"]["seeds"]["0"]["datasets"]["AggreFact-XSum"]["bacc_ci95"][0] - 0.02))
    run("summary change: WiCE seeded-recall Wilson upper end plus 0.001",
        lambda s: s["summary"]["seeds"]["0"]["datasets"]["WiCE"]["seeded_recall_wilson"].__setitem__(1, s["summary"]["seeds"]["0"]["datasets"]["WiCE"]["seeded_recall_wilson"][1] + 0.001))
    run("sensitivity change: entity-free macro gap plus 0.001", lambda s: s["sens"].update(gap_macro_without_dropped=s["sens"]["gap_macro_without_dropped"] + 0.001))
    run("sample change: a base-random uid replaced by another WiCE claim",
        lambda s: s["xrun"]["samples"]["base-random"].__setitem__(-1, other))
    return tests


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/crosscheck-validation.json")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--first-rerun", default="private/validate-recheck/extension-validation.json",
                    help="a second run of validate/validate_extension.py, compared with its kept record")
    a = ap.parse_args(argv)
    out = os.path.join(ROOT, a.out)
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {out}")
    j = lambda *p: os.path.join(ROOT, *p)  # noqa: E731
    files = ["results/test/base-scores.jsonl"] + [f"results/test/seeded-scores-s{s}.jsonl" for s in SEEDS] + [
        "results/test-amendment-1/summary.json", "results/test-amendment-1/reproduction.json", "results/test-amendment-1/progress.jsonl",
        "results/audit-sensitivity.json", "results/extension-validation.json", "results/extension-run.json",
        "results/crosscheck/upstream-scores.jsonl", "results/crosscheck/run.json"]
    inputs = {f: sha256(j(f)) for f in files}
    private_inputs = {f: sha256(j(f)) for f in ("private/audit-sheet.jsonl", "private/audit-sheet-marked.jsonl")}
    c = Checks()
    for p, want in SOURCE_SHA.items():
        c.add(f"source sha256 {os.path.basename(p)} equals PROTOCOL.md", sha256(p) == want)
    recorded = read_jsonl(j("results/test-amendment-1/progress.jsonl"))[0]["sha256"]
    for f in files[:6]:
        c.add(f"{f} sha256 equals the hash AMENDMENT-1 recorded", recorded.get(os.path.basename(f)) == inputs[f])
    ev = read_json(j("results/extension-validation.json"))
    c.add("first validation record passed", ev.get("passed") is True and all(t.get("rejected") for t in ev.get("corruption_tests", [])))
    for f, h in ev.get("inputs", {}).items():
        c.add(f"unchanged since the first validation: {f}", sha256(j(f)) == h)
    if os.path.exists(j(a.first_rerun)):
        c.add("validate_extension.py run again reproduces results/extension-validation.json exactly", read_json(j(a.first_rerun)) == ev,
              f"compared with {a.first_rerun}")
    else:
        c.add("validate_extension.py run again reproduces results/extension-validation.json exactly", False, f"{a.first_rerun} missing")
    xr = read_json(j("results/extension-run.json"))
    c.add("extension-run.json: sealed run exit 1 kept as a failure, amendment exit 0, every listed output exists",
          xr.get("exit_code") == 1 and xr.get("failure_kept") is True and xr.get("amendment", {}).get("exit_code") == 0
          and all(os.path.exists(j(o)) for o in xr.get("outputs", [])))
    st = {"cohort": cohort(), "base": read_jsonl(j("results/test/base-scores.jsonl")),
          "seeded": {s: read_jsonl(j(f"results/test/seeded-scores-s{s}.jsonl")) for s in SEEDS},
          "summary": read_json(j("results/test-amendment-1/summary.json")), "repro": read_json(j("results/test-amendment-1/reproduction.json")),
          "xrun": read_json(j("results/crosscheck/run.json")), "xup": read_jsonl(j("results/crosscheck/upstream-scores.jsonl")),
          "sheet": read_jsonl(j("private/audit-sheet.jsonl")), "marked": read_jsonl(j("private/audit-sheet-marked.jsonl")),
          "sens": read_json(j("results/audit-sensitivity.json")), "ev": ev}
    items, res = substantive(st, a.n_boot)
    items = c.items + items
    corruption = corruption_suite(st, a.n_boot)
    all_scores = [r["score"] for r in st["base"]] + [r["score"] for s in SEEDS for r in st["seeded"][s]]
    dist = [abs(x - 0.5) for x in all_scores]
    pt0, bs0 = res["seeds"][0]
    ef_pt, ef_bs = res["entity_free"]
    rec = {
        "validator": "validate/validate_crosscheck.py",
        "label": "separately implemented local validation",
        "environment": {"python": sys.version.split()[0], "scikit-learn": sklearn.__version__, "numpy": np.__version__,
                        "venv": "environment/.venv-validate (environment/validate/uv.lock)"},
        "inputs": inputs,
        "private_inputs_sha256": private_inputs,
        "passed": all(i["ok"] for i in items) and all(t["rejected"] for t in corruption),
        "n_checks": len(items), "n_failed": sum(not i["ok"] for i in items),
        "checks": items,
        "corruption_tests": corruption,
        "notes": [
            "BAcc, natural and seeded recall, per-type recall and the confusion counts come from scikit-learn (balanced_accuracy_score, recall_score with pos_label 0, confusion_matrix); recall is the share of unsupported claims scored at or below 0.5",
            f"own stratified document-cluster bootstrap: per dataset, multinomial weights over its documents (k draws from k), {a.n_boot} resamples, numpy default_rng seed {BOOT_SEED}, the same weights for every edit seed; percentile intervals; ends compared with the producer's at {CI_TOL} (gaps, BAcc), {RATIO_TOL} (miss ratios), SDs at {SD_TOL}",
            "upstream cross-check: validate/upstream_rescore.py ran the upstream Inferencer code (commit b58b9fa) on the local model files; tolerance 1e-3 from PROTOCOL.md, Validation scope",
            f"Wilson ends are compared at {WILSON_TOL}: this file uses z = 1.959963984540054, and the reported ends back-solve to z = 1.959964",
            "audit counts are recomputed from the private marked sheet; only counts enter this record. The marks were made by a stage agent, not a human (results/audit-sensitivity.json, auditor field)",
            "corruption tests run every check except the file-hash checks, which would reject any edit on their own",
        ],
        "recomputed": {
            "scikit_learn": {d: {"balanced_accuracy_score": pt0["datasets"][d]["bacc"], "bacc_x100": 100 * pt0["datasets"][d]["bacc"],
                                 "table2": REPORTED[d], "confusion": pt0["datasets"][d]["confusion"],
                                 "supported_rejection_rate": pt0["datasets"][d]["supported_rejection_rate"]} for d in DATASETS},
            "scikit_learn_mean_bacc_x100": 100 * pt0["avg_bacc"],
            "supported_rejection_rate_note": "share of label-1 claims scored at or below 0.5; a checker rejecting claims at random at this rate would catch natural and seeded errors at this same rate (recall baseline)",
            "primary_endpoint": pt0["gap_macro"], "primary_endpoint_ci95_own_bootstrap": bs0["gap_macro_ci95"],
            "decision": decision(pt0["gap_macro"], bs0["gap_macro_ci95"]),
            "per_seed": {str(s): {"gap_macro": res["seeds"][s][0]["gap_macro"], "gap_macro_ci95": res["seeds"][s][1]["gap_macro_ci95"],
                                  "gap_natural": res["seeds"][s][0]["gap_natural"], "gap_natural_ci95": res["seeds"][s][1]["gap_natural_ci95"],
                                  "per_dataset": {d: {"natural_recall": res["seeds"][s][0]["datasets"][d]["natural_recall"],
                                                      "seeded_recall": res["seeds"][s][0]["datasets"][d]["seeded_recall"],
                                                      "natural_n": res["seeds"][s][0]["datasets"][d]["n_unsupported"],
                                                      "seeded_n": res["seeds"][s][0]["datasets"][d]["seeded_n"],
                                                      "gap": res["seeds"][s][0]["datasets"][d]["gap"],
                                                      "gap_ci95": res["seeds"][s][1]["per_dataset_gap_ci95"][d]} for d in DATASETS}}
                         for s in SEEDS},
            "entity_free_seed0": {"dropped": res["dropped"], "gap_macro": ef_pt["gap_macro"], "gap_macro_ci95": ef_bs["gap_macro_ci95"],
                                  "gap_natural": ef_pt["gap_natural"], "gap_natural_ci95": ef_bs["gap_natural_ci95"],
                                  "per_dataset": {d: {"natural_n": ef_pt["datasets"][d]["n_unsupported"], "seeded_n": ef_pt["datasets"][d]["seeded_n"],
                                                      "gap": ef_pt["datasets"][d]["gap"], "gap_ci95": ef_bs["per_dataset_gap_ci95"][d]} for d in DATASETS}},
            "audit_validity": res["validity"],
            "upstream_crosscheck": {"by_sample": res["xcheck"], "cpu_vs_mps_max_abs_diff": res["device_diff"]},
            "threshold_margin": {"scores": len(all_scores), "min_abs_distance_to_0.5": min(dist),
                                 "within_1e-3": sum(x <= 1e-3 for x in dist), "within_1e-4": sum(x <= 1e-4 for x in dist)},
        },
    }
    with open(out, "x") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({"passed": rec["passed"], "n_checks": rec["n_checks"], "n_failed": rec["n_failed"],
                      "failed": [i["name"] + ": " + i["detail"] for i in items if not i["ok"]][:30],
                      "corruptions_rejected": f"{sum(t['rejected'] for t in corruption)}/{len(corruption)}",
                      "not_rejected": [t["name"] for t in corruption if not t["rejected"]]}, indent=1))
    sys.exit(0 if rec["passed"] else 1)


if __name__ == "__main__":
    main()
