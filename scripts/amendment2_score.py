"""AMENDMENT-2, part 1: seed the supported test claims the checker rejected, then score them.

The sealed run seeded only gold-supported claims MiniCheck accepted (score > 0.5). This script
applies the same sealed generator (src/seed.seed_all, spaCy entities from the first 100,000
characters of the document, edit seeds 0 to 4) to the gold-supported test claims with score <= 0.5
in results/test/base-scores.jsonl, and scores them with the sealed scorer (src/scorer.Scorer,
float32 on MPS, 4 chunks per pass, 32 claims per scoring call).

Before scoring, it regenerates the seed-0 edits of the accepted claims and compares them with the
kept private/test-seeded-s0.jsonl, so the generator is shown to be the one the sealed run used.

Writes (refuses to overwrite): results/test-amendment-2/seeded-rejected-scores-s{0..4}.jsonl,
results/test-amendment-2/score-progress.jsonl, results/test-amendment-2/generator-check.json,
private/test-seeded-rejected-s{0..4}.jsonl (edited claim text stays private).
"""
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, "../../toolkit")
os.environ.setdefault("NLTK_DATA", "../../cache/nltk_data")

from prt.integrity import append_progress, check_seal, open_new  # noqa: E402

SEEDS = (0, 1, 2, 3, 4)
OUT = "results/test-amendment-2"


def require_seals():
    for seal in ("results/freeze.json", "results/freeze-amendment-1.json", "results/freeze-amendment-2.json"):
        if not os.path.exists(os.path.join(ROOT, seal)):
            sys.exit(f"refusing to run: no seal at {seal}")
        changed = check_seal(ROOT, seal)
        if changed:
            sys.exit(f"refusing to run: {seal} broken: " + "; ".join(changed))


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def main():
    require_seals()
    out = os.path.join(ROOT, OUT)
    os.makedirs(out, exist_ok=True)
    targets = [os.path.join(out, f"seeded-rejected-scores-s{s}.jsonl") for s in SEEDS] + [os.path.join(out, "generator-check.json")]
    for t in targets:
        if os.path.exists(t):
            sys.exit(f"refusing to overwrite existing {t}")
    from src import data, pipeline, seed as seeding, stats
    from src.scorer import Scorer
    prog = os.path.join(out, "score-progress.jsonl")
    recs = data.load_all("test")
    base = {b["uid"]: b for b in read_jsonl(os.path.join(ROOT, "results/test/base-scores.jsonl"))}
    if len(base) != len(recs) or any(r["uid"] not in base for r in recs):
        sys.exit("base scores do not match the loaded test records")
    nlp = pipeline.nlp_load()

    t0 = time.time()
    kept = {r["uid"]: r for r in read_jsonl(os.path.join(ROOT, "private/test-seeded-s0.jsonl"))}
    regen = pipeline.build_seeded(recs, list(base.values()), nlp, seed=0)
    same = sum(1 for s in regen if s["uid"] in kept and kept[s["uid"]]["claim"] == s["claim"])
    check = {"kept_seed0_edits": len(kept), "regenerated_seed0_edits": len(regen), "identical_claim_text": same,
             "passed": same == len(kept) == len(regen), "seconds": round(time.time() - t0, 1)}
    with open_new(os.path.join(out, "generator-check.json")) as f:
        json.dump(check, f, indent=1)
    append_progress(prog, {"stage": "generator-check", **check})
    if not check["passed"]:
        sys.exit("regenerated seed-0 edits differ from the kept ones; stopping before any scoring")

    rejected = [r for r in recs if r["label"] == 1 and stats.predict(base[r["uid"]]["score"]) == 0]
    counts = {d: sum(r["dataset"] == d for r in rejected) for d in data.DATASETS}
    append_progress(prog, {"stage": "rejected-supported", "n": len(rejected), "by_dataset": counts})
    ents = {r["uid"]: [(e.text, e.label_) for e in nlp(r["doc"][:100000]).ents] for r in rejected}
    scorer = Scorer(pipeline.model_dir())
    for sd in SEEDS:
        seeded = []
        for r in rejected:
            for kind, (text, info) in seeding.seed_all(r["claim"], r["doc"], nlp, seed=sd, doc_ents=ents[r["uid"]]).items():
                seeded.append({"uid": f"{r['uid']}:{kind}:s{sd}", "source_uid": r["uid"], "dataset": r["dataset"],
                               "cluster": r["cluster"], "doc": r["doc"], "claim": text, "label": 0, "edit": kind, "edit_info": info})
        with open_new(os.path.join(ROOT, f"private/test-seeded-rejected-s{sd}.jsonl")) as f:
            for s in seeded:
                f.write(json.dumps({k: s[k] for k in ("uid", "source_uid", "dataset", "claim", "edit", "edit_info")}) + "\n")
        t1 = time.time()
        ss = pipeline.score_records(scorer, seeded, prog)
        for row in ss:
            row["source"] = "rejected"
        append_progress(prog, {"stage": f"seeded-rejected-s{sd}", "n": len(ss), "seconds": round(time.time() - t1, 1)})
        pipeline.write_jsonl(os.path.join(out, f"seeded-rejected-scores-s{sd}.jsonl"), ss, open_new)
    print(json.dumps({"rejected_supported": counts, "generator_check": check}))


if __name__ == "__main__":
    main()
