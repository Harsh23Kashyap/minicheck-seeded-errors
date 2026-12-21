"""Load the three public-original datasets into one record format.

Each record: dataset, split, uid, doc, claim, label (1 supported, 0 unsupported), cluster (document hash).
Source texts stay in the shared cache; only uids, labels and scores are written into the package.
"""
import ast
import csv
import hashlib
import json
import os

CACHE = os.environ.get("PRT_CACHE", "../../cache")
AGGREFACT_CSV = os.path.join(CACHE, "src/Liyan06__AggreFact/data/aggre_fact_sota.csv")
WICE_DIR = os.path.join(CACHE, "src/ryokamoi__wice/data/entailment_retrieval/claim")

DATASETS = ("AggreFact-CNN", "AggreFact-XSum", "WiCE")
SPLITS = ("dev", "test")


def _cluster(doc):
    return hashlib.sha1(doc.encode("utf-8")).hexdigest()[:16]


def _aggrefact(origin, split):
    cut = {"dev": "val", "test": "test"}[split]
    name = {"cnndm": "AggreFact-CNN", "xsum": "AggreFact-XSum"}[origin]
    out = []
    with open(AGGREFACT_CSV, newline="", encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if row["origin"] != origin or row["cut"] != cut:
                continue
            out.append({
                "dataset": name, "split": split, "uid": f"{name}:{split}:{i}",
                "doc": row["doc"], "claim": row["summary"], "label": int(row["label"]),
                "cluster": _cluster(row["doc"]),
            })
    return out


def _wice(split):
    out = []
    with open(os.path.join(WICE_DIR, f"{split}.jsonl"), encoding="utf-8") as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            evidence = ast.literal_eval(row["evidence"]) if isinstance(row["evidence"], str) else row["evidence"]
            doc = "\n".join(evidence)
            out.append({
                "dataset": "WiCE", "split": split, "uid": f"WiCE:{split}:{i}",
                "doc": doc, "claim": row["claim"], "label": 1 if row["label"] == "supported" else 0,
                "cluster": _cluster(doc),
            })
    return out


def load(dataset, split):
    if dataset == "AggreFact-CNN":
        return _aggrefact("cnndm", split)
    if dataset == "AggreFact-XSum":
        return _aggrefact("xsum", split)
    if dataset == "WiCE":
        return _wice(split)
    raise ValueError(dataset)


def load_all(split):
    return [r for d in DATASETS for r in load(d, split)]
