"""Re-score a sample of test claims with the upstream MiniCheck Inferencer (PROTOCOL.md, Validation scope).

Upstream code: cache/src/MiniCheck at commit b58b9fa69acbd1015ec970fa65dd752413a053d2 (Apache-2.0),
used unmodified from the cache. Its package __init__ only checks for the NLTK 'punkt' tables and
downloads them when absent; this cache holds 'punkt_tab' (what NLTK 3.9 reads), so the package is
registered as a bare namespace and minicheck.inference is imported directly, which keeps the run
offline. Inferencer.__init__ loads the Hub id 'lytang/MiniCheck-Flan-T5-Large' with
device_map="auto"; here the object is built with the same attributes from the local, hash-checked
model directory instead, and everything after loading (sentence split, 500-word chunks, tokenizer
call, one decoder step, softmax over ids 3 and 209, max over chunks) is upstream code.

Samples (fixed before any upstream score exists):
  base-random    50 test claims drawn from the public cohort, 17 / 17 / 16 per dataset
  seeded-random  50 edit-seed-0 seeded claims, 13 number, 12 date, 13 entity, 12 negation
  base-near      the 10 base claims whose first-run score is closest to 0.5
  seeded-near    the 10 seed-0 seeded claims whose first-run score is closest to 0.5
Every sample is scored on MPS; base-random is scored on the CPU as well.

Writes results/crosscheck/upstream-scores.jsonl (uid, sample, device, score, per-chunk
probabilities; no claim or document text) and results/crosscheck/run.json. Refuses to overwrite.
It imports nothing from src/ or scripts/.

Usage (package root): environment/.venv/bin/python validate/upstream_rescore.py [--out results/crosscheck]
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time
import types

CACHE = "../../cache"
os.environ.setdefault("NLTK_DATA", os.path.join(CACHE, "nltk_data"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import pandas as pd  # noqa: E402
import torch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPSTREAM = os.path.join(CACHE, "src/MiniCheck")
UPSTREAM_COMMIT = "b58b9fa69acbd1015ec970fa65dd752413a053d2"
MODEL_DIR = os.path.join(CACHE, "models/lytang-MiniCheck-Flan-T5-Large-96eafd0")
MODEL_SHA256 = "bd72a771027ea375c6a47002fe1cb1c8b64120217b493f45db3003c03f24883e"  # FEASIBILITY.md
AGGRE = os.path.join(CACHE, "src/Liyan06__AggreFact/data/aggre_fact_sota.csv")
WICE = os.path.join(CACHE, "src/ryokamoi__wice/data/entailment_retrieval/claim/test.jsonl")
PER_DATASET = {"AggreFact-CNN": 17, "AggreFact-XSum": 17, "WiCE": 16}
PER_EDIT = {"number": 13, "date": 12, "entity": 13, "negation": 12}
N_NEAR = 10
SAMPLE_SEED = 3840


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def public_cohort():
    """uid -> (dataset, document, claim) from the public files, as PROTOCOL.md Data defines them."""
    out = {}
    df = pd.read_csv(AGGRE)
    test = df[df["cut"] == "test"]
    for origin, name in (("cnndm", "AggreFact-CNN"), ("xsum", "AggreFact-XSum")):
        for idx, row in test[test["origin"] == origin].iterrows():
            out[f"{name}:test:{idx}"] = (name, row["doc"], row["summary"])
    for i, row in enumerate(read_jsonl(WICE)):
        out[f"WiCE:test:{i}"] = ("WiCE", "\n".join(row["evidence"]), row["claim"])
    return out


def upstream_inferencer(device):
    pkg = types.ModuleType("minicheck")
    pkg.__path__ = [os.path.join(UPSTREAM, "minicheck")]
    sys.modules["minicheck"] = pkg
    from minicheck.inference import Inferencer
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    inf = Inferencer.__new__(Inferencer)
    inf.model_name = "flan-t5-large"
    inf.model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR, use_safetensors=True, dtype=torch.float32).to(device)
    inf.tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    inf.max_model_len = 2048
    inf.max_output_length = 256
    inf.model.eval()
    inf.batch_size = 16          # upstream MiniCheck(...) default
    inf.softmax = torch.nn.Softmax(dim=-1)
    inf.chunk_size = 500         # MiniCheck._score_inferencer for flan-t5-large
    return inf


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/crosscheck")
    a = ap.parse_args(argv)
    out = os.path.join(ROOT, a.out)
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {out}")
    import subprocess
    head = subprocess.run(["git", "-C", UPSTREAM, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != UPSTREAM_COMMIT:
        sys.exit(f"upstream clone at {head}, expected {UPSTREAM_COMMIT}")
    dirty = subprocess.run(["git", "-C", UPSTREAM, "status", "--porcelain", "minicheck"], capture_output=True, text=True).stdout.strip()
    if dirty:
        sys.exit(f"upstream minicheck/ has local changes: {dirty}")
    model_sha = sha256(os.path.join(MODEL_DIR, "model.safetensors"))
    if model_sha != MODEL_SHA256:
        sys.exit(f"model.safetensors sha256 {model_sha} != {MODEL_SHA256}")

    cohort = public_cohort()
    base = read_jsonl(os.path.join(ROOT, "results/test/base-scores.jsonl"))
    seeded = read_jsonl(os.path.join(ROOT, "results/test/seeded-scores-s0.jsonl"))
    texts = {r["uid"]: r for r in read_jsonl(os.path.join(ROOT, "private/test-seeded-s0.jsonl"))}

    rng = random.Random(SAMPLE_SEED)
    samples = {"base-random": [], "seeded-random": []}
    for d, k in PER_DATASET.items():
        samples["base-random"] += rng.sample(sorted(u for u, v in cohort.items() if v[0] == d), k)
    for e, k in PER_EDIT.items():
        samples["seeded-random"] += rng.sample(sorted(r["uid"] for r in seeded if r["edit"] == e), k)
    taken = set(samples["base-random"])
    samples["base-near"] = [r["uid"] for r in sorted(base, key=lambda r: abs(r["score"] - 0.5)) if r["uid"] not in taken][:N_NEAR]
    taken = set(samples["seeded-random"])
    samples["seeded-near"] = [r["uid"] for r in sorted(seeded, key=lambda r: abs(r["score"] - 0.5)) if r["uid"] not in taken][:N_NEAR]

    def pair(uid):
        if uid in cohort:
            return cohort[uid][1], cohort[uid][2]
        t = texts[uid]
        return cohort[t["source_uid"]][1], t["claim"]

    os.makedirs(out)
    rows, timings = [], {}
    plan = [("mps", s) for s in samples] + [("cpu", "base-random")]
    current, inf = None, None
    for device, name in plan:
        if device != current:
            if inf is None:
                inf = upstream_inferencer(device)
            else:
                inf.model.to(device)
                if current == "mps":
                    torch.mps.empty_cache()
            current = device
        uids = samples[name]
        docs, claims = zip(*(pair(u) for u in uids))
        t0 = time.time()
        max_probs, used_chunks, per_chunk = inf.fact_check(list(docs), list(claims))
        timings[f"{name}@{device}"] = round(time.time() - t0, 2)
        for u, mx, ch, pc in zip(uids, max_probs, used_chunks, per_chunk):
            rows.append({"uid": u, "sample": name, "device": device, "score": float(mx), "n_chunks": len(ch),
                         "chunk_probs": [float(x) for x in pc]})
    with open(os.path.join(out, "upstream-scores.jsonl"), "x") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    import nltk
    import transformers
    record = {"upstream": {"repo": "https://github.com/Liyan06/MiniCheck", "commit": head, "files": ["minicheck/inference.py", "minicheck/utils.py"],
                           "inference_py_sha256": sha256(os.path.join(UPSTREAM, "minicheck/inference.py"))},
              "model_dir": MODEL_DIR, "model_safetensors_sha256": model_sha,
              "loading": "Inferencer attributes set as upstream __init__ does for flan-t5-large; weights from the local directory, float32",
              "batch_size": 16, "chunk_size": 500, "max_model_len": 2048,
              "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": transformers.__version__, "nltk": nltk.__version__},
              "nltk_data": os.environ["NLTK_DATA"], "sample_seed": SAMPLE_SEED, "samples": samples, "seconds": timings, "rows": len(rows)}
    with open(os.path.join(out, "run.json"), "x") as f:
        json.dump(record, f, indent=1)
    print(json.dumps({"rows": len(rows), "seconds": timings}))


if __name__ == "__main__":
    main()
