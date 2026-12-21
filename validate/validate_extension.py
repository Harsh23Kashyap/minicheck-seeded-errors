"""Second implementation (validator) for the sealed test run and its AMENDMENT-1 analysis.

Written from PROTOCOL.md, the paper's metric (balanced accuracy at threshold 0.5) and the raw
score files only. It imports nothing from src/ or scripts/. It rebuilds the cohort from the public
source files, recomputes every reported count and endpoint, runs its own document-cluster
bootstrap, and plants corruptions to show the checks reject them.

Usage (from the package root, with environment/.venv/bin/python):
  validate/validate_extension.py [--scores results/test] [--summary results/test-amendment-1]
                                 [--out results/extension-validation.json] [--n-boot 10000]
"""
import argparse
import copy
import hashlib
import json
import math
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = "../../cache"
AGGRE = os.path.join(CACHE, "src/Liyan06__AggreFact/data/aggre_fact_sota.csv")
WICE = os.path.join(CACHE, "src/ryokamoi__wice/data/entailment_retrieval/claim/test.jsonl")
SOURCE_SHA = {AGGRE: "41084544be2303909cedd0fbea40f7322d5ac058d699179a6d80d43d76e5aba4",
              WICE: "4c91b9e9590cfcd8f8a0f7288b5ff315af8ade946d7bf26f50fbd671bb86dbe8"}
DATASETS = ("AggreFact-CNN", "AggreFact-XSum", "WiCE")
TYPES = ("number", "date", "entity", "negation")
SEEDS = (0, 1, 2, 3, 4)
REPORTED = {"AggreFact-CNN": 69.9, "AggreFact-XSum": 74.3, "WiCE": 72.2}
REPORTED_MEAN = 72.1
TOL_EACH, TOL_MEAN = 2.0, 1.5
EXACT = 1e-9          # recomputed point values must agree to this
CI_TOL = 0.01         # own bootstrap against the producer's: interval ends within 1 point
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


def expected_cohort():
    """uid -> (dataset, label, cluster) in source order, from the public files and PROTOCOL.md Data."""
    out = []
    df = pd.read_csv(AGGRE)
    test = df[df["cut"] == "test"]
    for origin, name in (("cnndm", "AggreFact-CNN"), ("xsum", "AggreFact-XSum")):
        for idx, row in test[test["origin"] == origin].iterrows():
            out.append((f"{name}:test:{idx}", name, int(row["label"]), hashlib.sha1(row["doc"].encode()).hexdigest()[:16]))
    for i, row in enumerate(read_jsonl(WICE)):
        doc = "\n".join(row["evidence"])
        out.append((f"WiCE:test:{i}", "WiCE", 1 if row["label"] == "supported" else 0, hashlib.sha1(doc.encode()).hexdigest()[:16]))
    return out


def accepted(score):
    return score > 0.5


def bacc(rows):
    pos = [r for r in rows if r["label"] == 1]
    neg = [r for r in rows if r["label"] == 0]
    tpr = sum(accepted(r["score"]) for r in pos) / len(pos)
    tnr = sum(not accepted(r["score"]) for r in neg) / len(neg)
    return (tpr + tnr) / 2


def recall(rows):
    """Share of unsupported claims scored at or below 0.5 (PROTOCOL.md, Primary endpoint)."""
    return sum(not accepted(r["score"]) for r in rows) / len(rows) if rows else float("nan")


def wilson(k, n):
    p = k / n
    den = 1 + Z * Z / n
    mid = (p + Z * Z / (2 * n)) / den
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / den
    return [mid - half, mid + half]


def endpoints(base, seeded):
    per = {}
    for d in DATASETS:
        b = [r for r in base if r["dataset"] == d]
        nat = [r for r in b if r["label"] == 0]
        sd = [r for r in seeded if r["dataset"] == d]
        nr, sr = recall(nat), recall(sd)
        caught = sum(not accepted(r["score"]) for r in nat)
        per[d] = {"n": len(b), "n_unsupported": len(nat), "bacc": bacc(b), "natural_recall": nr, "seeded_n": len(sd),
                  "seeded_recall": sr, "gap": sr - nr, "true_misses": len(nat) - caught,
                  "mills_estimated_misses": caught / sr - caught,
                  "probability_estimated_misses": sum(1 - r["score"] for r in b if accepted(r["score"]))}
    gap_macro = sum(per[d]["gap"] for d in DATASETS) / len(DATASETS)
    w = sum(per[d]["n_unsupported"] for d in DATASETS)
    gap_nat = sum(per[d]["gap"] * per[d]["n_unsupported"] for d in DATASETS) / w
    true = sum(per[d]["true_misses"] for d in DATASETS)
    mills = sum(per[d]["mills_estimated_misses"] for d in DATASETS)
    prob = sum(per[d]["probability_estimated_misses"] for d in DATASETS)
    types = {}
    for t in TYPES:
        rows = [r for r in seeded if r["edit"] == t]
        k = sum(not accepted(r["score"]) for r in rows)
        types[t] = {"n": len(rows), "recall": k / len(rows), "wilson": wilson(k, len(rows))}
    return {"datasets": per, "gap_macro": gap_macro, "gap_natural": gap_nat, "types": types,
            "misses": {"true": true, "mills": mills, "probability": prob, "mills_ratio": mills / true,
                       "probability_ratio": prob / true},
            "avg_bacc": sum(per[d]["bacc"] for d in DATASETS) / len(DATASETS)}


def cluster_bootstrap(base, seeded, n_boot, seed):
    """Resample source documents with replacement within each dataset, keeping all their claims."""
    rng = np.random.default_rng(seed)
    arrays = {}
    for d in DATASETS:
        clusters = sorted({r["cluster"] for r in base if r["dataset"] == d})
        pos = {c: i for i, c in enumerate(clusters)}
        k = len(clusters)

        def counts(rows, pred):
            v = np.zeros(k)
            for r in rows:
                if pred(r):
                    v[pos[r["cluster"]]] += 1
            return v
        b = [r for r in base if r["dataset"] == d]
        nat = [r for r in b if r["label"] == 0]
        sd = [r for r in seeded if r["dataset"] == d]
        arrays[d] = dict(k=k, nat_n=counts(nat, lambda r: True), nat_c=counts(nat, lambda r: not accepted(r["score"])),
                         sd_n=counts(sd, lambda r: True), sd_c=counts(sd, lambda r: not accepted(r["score"])),
                         acc_p=np.array([sum(1 - r["score"] for r in b if r["cluster"] == c and accepted(r["score"])) for c in clusters]))
    gaps = {d: np.empty(n_boot) for d in DATASETS}
    nat_w = {d: np.empty(n_boot) for d in DATASETS}
    true = np.zeros(n_boot)
    mills = np.zeros(n_boot)
    prob = np.zeros(n_boot)
    for d in DATASETS:
        a = arrays[d]
        idx = rng.integers(0, a["k"], size=(n_boot, a["k"]))
        w = np.apply_along_axis(np.bincount, 1, idx, minlength=a["k"])
        # elementwise sums, not BLAS matmul: Accelerate raises spurious floating-point warnings on matmul
        nn, nc, sn, sc = ((w * a[key]).sum(axis=1) for key in ("nat_n", "nat_c", "sd_n", "sd_c"))
        with np.errstate(invalid="ignore", divide="ignore"):
            nr, sr = nc / nn, sc / sn
            gaps[d] = sr - nr
            mills += nc / sr - nc
        nat_w[d] = nn
        true += nn - nc
        prob += (w * a["acc_p"]).sum(axis=1)
    macro = sum(gaps[d] for d in DATASETS) / len(DATASETS)
    weighted = sum(gaps[d] * nat_w[d] for d in DATASETS) / sum(nat_w[d] for d in DATASETS)

    def pct(x):
        x = x[np.isfinite(x)]
        return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"gap_macro_ci95": pct(macro), "gap_natural_ci95": pct(weighted),
                "per_dataset_gap_ci95": {d: pct(gaps[d]) for d in DATASETS},
                "mills_ratio_ci95": pct(mills / true), "probability_ratio_ci95": pct(prob / true)}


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


class Checks:
    def __init__(self):
        self.items = []

    def add(self, name, ok, detail=""):
        self.items.append({"name": name, "ok": bool(ok), "detail": detail})

    def close(self, name, a, b, tol=EXACT):
        ok = a is not None and b is not None and abs(a - b) <= tol
        self.add(name, ok, f"recomputed {a!r}, reported {b!r}, tolerance {tol}")


def substantive_checks(cohort, base, seeded_by_seed, summary, repro, ci=None):
    """Every check that does not rely on file hashes; corruption tests run these alone."""
    c = Checks()
    exp_uids = [u for u, *_ in cohort]
    c.add("base membership and order equal the public test splits", [r["uid"] for r in base] == exp_uids,
          f"{len(base)} rows against {len(exp_uids)} expected")
    exp = {u: (d, lab, cl) for u, d, lab, cl in cohort}
    bad_ds = [r["uid"] for r in base if r["uid"] in exp and r["dataset"] != exp[r["uid"]][0]]
    bad_lab = [r["uid"] for r in base if r["uid"] in exp and r["label"] != exp[r["uid"]][1]]
    bad_cl = [r["uid"] for r in base if r["uid"] in exp and r["cluster"] != exp[r["uid"]][2]]
    c.add("base dataset tags equal the source split", not bad_ds, f"{len(bad_ds)} mismatches")
    c.add("base labels equal the source labels", not bad_lab, f"{len(bad_lab)} mismatches")
    c.add("base clusters equal sha1(document)[:16]", not bad_cl, f"{len(bad_cl)} mismatches")
    counts = {d: sum(r["dataset"] == d for r in base) for d in DATASETS}
    c.add("split sizes 559 / 558 / 358", counts == {"AggreFact-CNN": 559, "AggreFact-XSum": 558, "WiCE": 358}, json.dumps(counts))
    nat = {d: sum(r["dataset"] == d and r["label"] == 0 for r in base) for d in DATASETS}
    c.add("natural errors 57 / 273 / 247 (PROTOCOL.md cohort)", nat == {"AggreFact-CNN": 57, "AggreFact-XSum": 273, "WiCE": 247}, json.dumps(nat))
    c.add("base scores finite and in [0, 1], n_chunks at least 1",
          all(isinstance(r["score"], float) and 0 <= r["score"] <= 1 and r["n_chunks"] >= 1 for r in base))
    c.add("no score exactly at the 0.5 threshold", all(r["score"] != 0.5 for r in base))
    by_uid = {r["uid"]: r for r in base}
    order = {r["uid"]: i for i, r in enumerate(base)}
    eligible = {r["uid"] for r in base if r["label"] == 1 and accepted(r["score"])}
    c.add("accepted supported claims (seeding pool)", len(eligible) > 0, f"{len(eligible)} claims")
    negation_scores = {}
    for sd, rows in seeded_by_seed.items():
        uids = [r["uid"] for r in rows]
        c.add(f"s{sd}: seeded uids unique", len(set(uids)) == len(uids), f"{len(uids)} rows")
        c.add(f"s{sd}: every seeded row is labelled 0", all(r["label"] == 0 for r in rows))
        c.add(f"s{sd}: every source is an accepted supported test claim", all(r["source_uid"] in eligible for r in rows))
        c.add(f"s{sd}: uid is source:edit:seed with a known edit type",
              all(r["edit"] in TYPES and r["uid"] == f"{r['source_uid']}:{r['edit']}:s{sd}" for r in rows))
        c.add(f"s{sd}: dataset and cluster inherited from the source",
              all(r["source_uid"] in by_uid and r["dataset"] == by_uid[r["source_uid"]]["dataset"]
                  and r["cluster"] == by_uid[r["source_uid"]]["cluster"] for r in rows))
        pos = [(order.get(r["source_uid"], -1), TYPES.index(r["edit"]) if r["edit"] in TYPES else -1) for r in rows]
        c.add(f"s{sd}: rows follow base order, edits in seeding order", pos == sorted(pos))
        c.add(f"s{sd}: seeded scores finite and in [0, 1]", all(isinstance(r["score"], float) and 0 <= r["score"] <= 1 for r in rows))
        negation_scores[sd] = {r["source_uid"]: r["score"] for r in rows if r["edit"] == "negation"}
    ref = negation_scores[SEEDS[0]]
    for sd in SEEDS[1:]:
        same = set(negation_scores[sd]) == set(ref)
        diff = max((abs(negation_scores[sd][u] - ref[u]) for u in ref if u in negation_scores[sd]), default=0.0)
        c.add(f"s{sd}: negation edits (no random choice) match seed 0 in membership and score",
              same and diff <= 1e-4, f"same set {same}, max score difference {diff:.2e}")
    for sd, rows in seeded_by_seed.items():
        rec = endpoints(base, rows)
        rep = summary["seeds"][str(sd)]
        c.close(f"s{sd}: primary macro gap", rec["gap_macro"], rep.get("primary_gap"))
        c.close(f"s{sd}: gap_macro field", rec["gap_macro"], rep.get("gap_macro"))
        c.close(f"s{sd}: natural-count-weighted gap", rec["gap_natural"], rep.get("gap_natural"))
        c.close(f"s{sd}: mean BAcc", rec["avg_bacc"], rep.get("avg_bacc"))
        for d in DATASETS:
            for key in ("n", "n_unsupported", "seeded_n", "true_misses"):
                c.add(f"s{sd}: {d} {key}", rec["datasets"][d][key] == rep["datasets"][d].get(key),
                      f"recomputed {rec['datasets'][d][key]}, reported {rep['datasets'][d].get(key)}")
            for key in ("bacc", "natural_recall", "seeded_recall", "mills_estimated_misses", "probability_estimated_misses"):
                c.close(f"s{sd}: {d} {key}", rec["datasets"][d][key], rep["datasets"][d].get(key))
        for t in TYPES:
            c.add(f"s{sd}: type {t} n", rec["types"][t]["n"] == rep["types"][t]["n"], f"{rec['types'][t]['n']} vs {rep['types'][t]['n']}")
            c.close(f"s{sd}: type {t} recall", rec["types"][t]["recall"], rep["types"][t]["recall"])
            for j in (0, 1):
                c.close(f"s{sd}: type {t} Wilson end {j}", rec["types"][t]["wilson"][j], rep["types"][t]["wilson"][j], 1e-3)
        c.add(f"s{sd}: true misses", rec["misses"]["true"] == rep["misses"]["true"], f"{rec['misses']['true']} vs {rep['misses']['true']}")
        for key in ("mills", "probability", "mills_ratio", "probability_ratio"):
            c.close(f"s{sd}: misses {key}", rec["misses"][key], rep["misses"][key])
    gaps = [endpoints(base, seeded_by_seed[s])["gap_macro"] for s in SEEDS]
    for j, s in enumerate(SEEDS):
        c.close(f"seed spread entry s{s}", gaps[j], summary["seed_spread"]["gaps"][j])
    c.close("seed spread min", min(gaps), summary["seed_spread"]["min"])
    c.close("seed spread max", max(gaps), summary["seed_spread"]["max"])
    first = endpoints(base, seeded_by_seed[SEEDS[0]])
    for d in DATASETS:
        ours = 100 * first["datasets"][d]["bacc"]
        c.add(f"reproduction {d} ours", round(ours, 2) == repro[d]["ours"], f"{ours:.4f} vs {repro[d]['ours']}")
        c.add(f"reproduction {d} within flag", (abs(ours - REPORTED[d]) <= TOL_EACH) == repro[d]["within"])
    mean = 100 * first["avg_bacc"]
    c.add("reproduction mean ours", round(mean, 2) == repro["mean"]["ours"], f"{mean:.4f} vs {repro['mean']['ours']}")
    c.add("reproduction mean within flag", (abs(mean - REPORTED_MEAN) <= TOL_MEAN) == repro["mean"]["within"])
    if ci is not None:
        rep = summary["seeds"]["0"]
        for key, rkey in (("gap_macro_ci95", "primary_gap_ci95"), ("gap_natural_ci95", "gap_natural_ci95"),
                          ("mills_ratio_ci95", None), ("probability_ratio_ci95", None)):
            r = rep["misses"][key] if rkey is None else rep[rkey]
            tol = CI_TOL if rkey else 0.05
            for j in (0, 1):
                c.close(f"s0: own cluster bootstrap {key} end {j}", ci[key][j], r[j], tol)
        c.add("s0: decision rule from the recomputed gap and own interval",
              decision(first["gap_macro"], ci["gap_macro_ci95"]) == decision(rep["primary_gap"], rep["primary_gap_ci95"]),
              f"own: {decision(first['gap_macro'], ci['gap_macro_ci95'])}; reported: {decision(rep['primary_gap'], rep['primary_gap_ci95'])}")
    return c.items


def corruption_suite(cohort, base, seeded, summary, repro):
    """Plant one corruption at a time in memory; each must make at least one substantive check fail."""
    tests = []

    def run(name, mutate):
        b, s, su, rp = copy.deepcopy(base), copy.deepcopy(seeded), copy.deepcopy(summary), copy.deepcopy(repro)
        mutate(b, s, su, rp)
        failed = [i["name"] for i in substantive_checks(cohort, b, s, su, rp) if not i["ok"]]
        tests.append({"name": name, "rejected": bool(failed), "failed_checks": failed[:6], "n_failed": len(failed)})

    nat_caught = next(i for i, r in enumerate(base) if r["label"] == 0 and not accepted(r["score"]))
    acc_pos = next(i for i, r in enumerate(base) if r["label"] == 1 and accepted(r["score"]))

    def swap(rows, i, j):
        rows[i], rows[j] = rows[j], rows[i]
    run("reorder: swap two base rows", lambda b, s, su, rp: swap(b, 0, 1))
    run("reorder: swap two seed-0 rows", lambda b, s, su, rp: swap(s[0], 0, len(s[0]) - 1))
    run("score change: a caught natural error moved above 0.5", lambda b, s, su, rp: b[nat_caught].update(score=0.9))
    run("score change: accepted claim score minus 0.001 (no threshold crossing)",
        lambda b, s, su, rp: b[acc_pos].update(score=b[acc_pos]["score"] - 0.001))
    run("score change: a seed-0 edit moved across 0.5",
        lambda b, s, su, rp: s[0][0].update(score=0.9 if s[0][0]["score"] <= 0.5 else 0.1))
    run("membership change: drop one base row", lambda b, s, su, rp: b.pop(5))
    run("membership change: duplicate one base row", lambda b, s, su, rp: b.insert(6, dict(b[6])))
    run("membership change: drop one seed-0 edit", lambda b, s, su, rp: s[0].pop(10))
    run("membership change: seed-2 row moved into seed 0 with its uid",
        lambda b, s, su, rp: s[0].append(dict(s[2][3])))
    run("label flip: one base label 1 to 0", lambda b, s, su, rp: b[acc_pos].update(label=0))
    run("label flip: one seeded label 0 to 1", lambda b, s, su, rp: s[0][0].update(label=1))
    run("split change: a row tagged with another dataset", lambda b, s, su, rp: b[0].update(dataset="AggreFact-XSum"))
    run("cluster change: a row moved to another document", lambda b, s, su, rp: b[0].update(cluster=b[1]["cluster"] if b[1]["cluster"] != b[0]["cluster"] else "0" * 16))
    run("summary change: primary gap plus 0.001",
        lambda b, s, su, rp: su["seeds"]["0"].update(primary_gap=su["seeds"]["0"]["primary_gap"] + 0.001))
    run("summary change: reproduction BAcc edited", lambda b, s, su, rp: rp["WiCE"].update(ours=rp["WiCE"]["ours"] + 0.5))
    return tests


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default="results/test")
    ap.add_argument("--summary", default="results/test-amendment-1")
    ap.add_argument("--out", default="results/extension-validation.json")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--boot-seed", type=int, default=290)
    a = ap.parse_args(argv)
    out = os.path.join(ROOT, a.out)
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {out}")
    sdir, adir = os.path.join(ROOT, a.scores), os.path.join(ROOT, a.summary)
    names = ["base-scores.jsonl"] + [f"seeded-scores-s{s}.jsonl" for s in SEEDS]
    paths = {os.path.join(a.scores, n): os.path.join(sdir, n) for n in names}
    paths[os.path.join(a.summary, "summary.json")] = os.path.join(adir, "summary.json")
    paths[os.path.join(a.summary, "reproduction.json")] = os.path.join(adir, "reproduction.json")
    inputs = {rel: sha256(p) for rel, p in paths.items()}
    checks = Checks()
    for p, want in SOURCE_SHA.items():
        checks.add(f"source sha256 {os.path.basename(p)} equals PROTOCOL.md", sha256(p) == want)
    recorded = read_jsonl(os.path.join(adir, "progress.jsonl"))[0]["sha256"]
    for n in names:
        checks.add(f"{n} sha256 equals the hash the analysis recorded", recorded.get(n) == inputs[os.path.join(a.scores, n)])
    cohort = expected_cohort()
    base = read_jsonl(os.path.join(sdir, "base-scores.jsonl"))
    seeded = {s: read_jsonl(os.path.join(sdir, f"seeded-scores-s{s}.jsonl")) for s in SEEDS}
    with open(os.path.join(adir, "summary.json")) as f:
        summary = json.load(f)
    with open(os.path.join(adir, "reproduction.json")) as f:
        repro = json.load(f)
    try:
        from sklearn.metrics import balanced_accuracy_score
        for d in DATASETS:
            rows = [r for r in base if r["dataset"] == d]
            sk = balanced_accuracy_score([r["label"] for r in rows], [int(accepted(r["score"])) for r in rows])
            checks.close(f"scikit-learn balanced_accuracy_score {d}", sk, summary["seeds"]["0"]["datasets"][d]["bacc"])
        sk_note = "scikit-learn used"
    except ImportError:
        sk_note = "scikit-learn not installed in this environment; BAcc recomputed by its definition (mean of TPR and TNR)"
    ci = cluster_bootstrap(base, seeded[0], a.n_boot, a.boot_seed)
    items = checks.items + substantive_checks(cohort, base, seeded, summary, repro, ci)
    corruption = corruption_suite(cohort, base, seeded, summary, repro)
    first = endpoints(base, seeded[0])
    rec = {
        "validator": "validate/validate_extension.py",
        "inputs": inputs,
        "passed": all(i["ok"] for i in items) and all(t["rejected"] for t in corruption),
        "n_checks": len(items), "n_failed": sum(not i["ok"] for i in items),
        "checks": items,
        "corruption_tests": corruption,
        "notes": [sk_note,
                  f"own document-cluster bootstrap: {a.n_boot} resamples, stratified by dataset, numpy default_rng seed {a.boot_seed}; "
                  f"interval ends compared with the producer's at {CI_TOL} (gaps) and 0.05 (miss ratios), since the two bootstraps use different random streams",
                  "corruption tests run every check except the file-hash checks, which would reject any edit on their own"],
        "recomputed": {
            "primary_endpoint": first["gap_macro"],
            "primary_endpoint_ci95_own_bootstrap": ci["gap_macro_ci95"],
            "decision": decision(first["gap_macro"], ci["gap_macro_ci95"]),
            "gap_natural_weighted": first["gap_natural"], "gap_natural_ci95_own_bootstrap": ci["gap_natural_ci95"],
            "per_dataset": {d: {"natural_recall": first["datasets"][d]["natural_recall"], "seeded_recall": first["datasets"][d]["seeded_recall"],
                                "gap": first["datasets"][d]["gap"], "gap_ci95": ci["per_dataset_gap_ci95"][d],
                                "natural_n": first["datasets"][d]["n_unsupported"], "seeded_n": first["datasets"][d]["seeded_n"],
                                "bacc": first["datasets"][d]["bacc"]} for d in DATASETS},
            "mean_bacc": first["avg_bacc"],
            "misses": first["misses"], "mills_ratio_ci95_own_bootstrap": ci["mills_ratio_ci95"],
            "probability_ratio_ci95_own_bootstrap": ci["probability_ratio_ci95"],
            "seed_gaps": [endpoints(base, seeded[s])["gap_macro"] for s in SEEDS],
        },
    }
    with open(out, "x") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({"passed": rec["passed"], "n_checks": rec["n_checks"], "n_failed": rec["n_failed"],
                      "failed": [i["name"] + ": " + i["detail"] for i in items if not i["ok"]],
                      "corruptions_rejected": f"{sum(t['rejected'] for t in corruption)}/{len(corruption)}",
                      "recomputed": {k: rec["recomputed"][k] for k in ("primary_endpoint", "primary_endpoint_ci95_own_bootstrap", "decision")},
                      "per_dataset_gap_ci95": ci["per_dataset_gap_ci95"]}, indent=1))
    sys.exit(0 if rec["passed"] else 1)


if __name__ == "__main__":
    main()
