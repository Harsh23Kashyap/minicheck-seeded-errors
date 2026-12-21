"""Shared steps for the development and the sealed test runs: score, seed, analyse."""
import json
import math
import os
import time

import numpy as np

from . import seed as seeding
from . import stats

MIN_TYPE_N = 20


def score_records(scorer, records, progress_path=None, batch=32):
    out = []
    for b in range(0, len(records), batch):
        chunk = records[b:b + batch]
        t0 = time.time()
        res = scorer.score([(r["doc"], r["claim"]) for r in chunk])
        for r, (mx, per) in zip(chunk, res):
            out.append({"uid": r["uid"], "dataset": r["dataset"], "cluster": r["cluster"], "label": r["label"],
                        "score": mx, "n_chunks": len(per), **({"edit": r["edit"], "source_uid": r["source_uid"]} if "edit" in r else {})})
        if progress_path:
            with open(progress_path, "a") as f:
                f.write(json.dumps({"done": len(out), "of": len(records), "batch_seconds": round(time.time() - t0, 3)}) + "\n")
    return out


def build_seeded(records, scored, nlp, seed):
    """Seeded claims from gold-supported claims the checker accepts (score > 0.5)."""
    by_uid = {s["uid"]: s for s in scored}
    out = []
    for r in records:
        s = by_uid[r["uid"]]
        if r["label"] != 1 or stats.predict(s["score"]) != 1:
            continue
        doc_ents = [(e.text, e.label_) for e in nlp(r["doc"][:100000]).ents]
        for kind, (text, info) in seeding.seed_all(r["claim"], r["doc"], nlp, seed=seed, doc_ents=doc_ents).items():
            out.append({"uid": f"{r['uid']}:{kind}:s{seed}", "source_uid": r["uid"], "dataset": r["dataset"],
                        "cluster": r["cluster"], "doc": r["doc"], "claim": text, "label": 0, "edit": kind, "edit_info": info})
    return out


def _recall_unsupported(items):
    if not items:
        return float("nan")
    return float(np.mean([stats.predict(i["score"]) == 0 for i in items]))


PRIMARY_GAP = "macro"


def gap_stat(items, datasets, weighting="macro"):
    """Within-dataset (seeded recall minus natural recall), combined over datasets.

    weighting "macro": equal weight per dataset. "natural": weight per dataset proportional to its
    number of natural errors in the sample (recomputed inside each bootstrap resample).
    items carry kind 'natural' or 'seeded'.
    """
    diffs, weights = [], []
    for d in datasets:
        nat = [i for i in items if i["dataset"] == d and i["kind"] == "natural"]
        sed = [i for i in items if i["dataset"] == d and i["kind"] == "seeded"]
        if nat and sed:
            diffs.append(_recall_unsupported(sed) - _recall_unsupported(nat))
            weights.append(1.0 if weighting == "macro" else float(len(nat)))
    if not diffs:
        return float("nan")
    return float(np.average(diffs, weights=weights))


def miss_estimates(items, datasets):
    """Total true misses, error-seeding estimate and probability estimate over datasets."""
    true = mills = prob = 0.0
    for d in datasets:
        base = [i for i in items if i["dataset"] == d and i["kind"] == "base"]
        nat = [i for i in base if i["label"] == 0]
        sd = [i for i in items if i["dataset"] == d and i["kind"] == "seeded"]
        accepted = [i for i in base if stats.predict(i["score"]) == 1]
        k_nat = sum(stats.predict(i["score"]) == 0 for i in nat)
        k_sed = sum(stats.predict(i["score"]) == 0 for i in sd)
        true += sum(i["label"] == 0 for i in accepted)
        mills += stats.mills_estimate(k_nat, k_sed, len(sd)) - k_nat
        prob += sum(1 - i["score"] for i in accepted)
    return true, mills, prob


def analyse(base, seeded, datasets, n_boot=2000, boot_seed=0):
    natural = [dict(i, kind="natural") for i in base if i["label"] == 0]
    sed = [dict(i, kind="seeded") for i in seeded]
    items = natural + sed
    out = {"datasets": {}, "types": {}}
    for d in datasets:
        b = [i for i in base if i["dataset"] == d]
        labels = [i["label"] for i in b]
        preds = [stats.predict(i["score"]) for i in b]
        nat = [i for i in natural if i["dataset"] == d]
        sd = [i for i in sed if i["dataset"] == d]
        k_nat = sum(stats.predict(i["score"]) == 0 for i in nat)
        k_sed = sum(stats.predict(i["score"]) == 0 for i in sd)
        accepted = [i for i in b if stats.predict(i["score"]) == 1]
        true_misses = sum(i["label"] == 0 for i in accepted)
        mills_total = stats.mills_estimate(k_nat, k_sed, len(sd))
        boot_bacc = stats.cluster_bootstrap(b, lambda s: stats.balanced_accuracy([i["label"] for i in s], [stats.predict(i["score"]) for i in s]), n_boot, boot_seed)
        out["datasets"][d] = {
            "n": len(b), "n_unsupported": len(nat), "bacc": stats.balanced_accuracy(labels, preds) if b else float("nan"),
            "bacc_ci95": stats.percentile_ci(boot_bacc) if b else None,
            "natural_recall": k_nat / len(nat) if nat else float("nan"), "natural_recall_wilson": stats.wilson(k_nat, len(nat)),
            "seeded_n": len(sd), "seeded_recall": k_sed / len(sd) if sd else float("nan"), "seeded_recall_wilson": stats.wilson(k_sed, len(sd)),
            "true_misses": true_misses, "mills_estimated_misses": (mills_total - k_nat) if math.isfinite(mills_total) else None,
            "probability_estimated_misses": float(sum(1 - i["score"] for i in accepted)),
        }
    for kind in seeding.EDIT_TYPES:
        sd = [i for i in sed if i["edit"] == kind]
        k = sum(stats.predict(i["score"]) == 0 for i in sd)
        out["types"][kind] = {"n": len(sd), "recall": k / len(sd) if sd else float("nan"), "wilson": stats.wilson(k, len(sd)),
                              "reported": len(sd) >= MIN_TYPE_N}
    for w in ("macro", "natural"):
        boot = stats.cluster_bootstrap(items, lambda s, w=w: gap_stat(s, datasets, w), n_boot, boot_seed)
        out[f"gap_{w}"] = gap_stat(items, datasets, w)
        out[f"gap_{w}_ci95"] = stats.percentile_ci(boot)
        out[f"gap_{w}_boot_sd"] = float(np.nanstd(boot))
    out["primary_gap_weighting"] = PRIMARY_GAP
    out["primary_gap"] = out[f"gap_{PRIMARY_GAP}"]
    out["primary_gap_ci95"] = out[f"gap_{PRIMARY_GAP}_ci95"]
    out["primary_gap_boot_sd"] = out[f"gap_{PRIMARY_GAP}_boot_sd"]
    tm = sum(v["true_misses"] for v in out["datasets"].values())
    mm = [v["mills_estimated_misses"] for v in out["datasets"].values()]
    out["misses"] = {"true": tm, "mills": float(sum(mm)) if all(m is not None for m in mm) else None,
                     "probability": float(sum(v["probability_estimated_misses"] for v in out["datasets"].values()))}
    mitems = [dict(i, kind="base") for i in base] + sed

    def _ratio(which):
        def f(sample):
            t, m, p = miss_estimates(sample, datasets)
            return (m if which == "mills" else p) / t if t else float("nan")
        return f

    for which in ("mills", "probability"):
        arr = stats.cluster_bootstrap(mitems, _ratio(which), n_boot, boot_seed)
        out["misses"][which + "_ratio"] = _ratio(which)(mitems)
        out["misses"][which + "_ratio_ci95"] = stats.percentile_ci(arr)
    out["avg_bacc"] = float(np.mean([v["bacc"] for v in out["datasets"].values()]))
    return out


def write_jsonl(path, rows, opener):
    with opener(path) as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def nlp_load():
    import spacy
    return spacy.load("en_core_web_sm")


def model_dir():
    from .scorer import default_model_dir
    return os.environ.get("MINICHECK_DIR", default_model_dir())
