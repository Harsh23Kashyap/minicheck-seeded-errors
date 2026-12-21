"""Development-slice run (before the seal): baseline scores on the validation splits, then seeded edits (seed 0).

Writes scores only (uids, labels, scores) to results/dev/; seeded claim texts go to private/dev-seeded.jsonl.
Refuses to overwrite: every output is opened in exclusive mode.
"""
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, "../../toolkit")
os.environ.setdefault("NLTK_DATA", "../../cache/nltk_data")

from prt.integrity import open_new  # noqa: E402
from src import data, pipeline  # noqa: E402
from src.scorer import Scorer  # noqa: E402

OUT = os.path.join(ROOT, "results/dev")


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    os.makedirs(OUT, exist_ok=True)
    recs = data.load_all("dev")
    if limit:
        recs = [r for d in data.DATASETS for r in [x for x in recs if x["dataset"] == d][:limit]]
    t0 = time.time()
    scorer = Scorer(pipeline.model_dir())
    base = pipeline.score_records(scorer, recs, os.path.join(OUT, "progress-base.jsonl"))
    t_base = time.time() - t0
    pipeline.write_jsonl(os.path.join(OUT, "base-scores.jsonl"), base, open_new)
    nlp = pipeline.nlp_load()
    seeded = pipeline.build_seeded(recs, base, nlp, seed=0)
    with open_new(os.path.join(ROOT, "private/dev-seeded.jsonl")) as f:
        for s in seeded:
            f.write(json.dumps({k: s[k] for k in ("uid", "source_uid", "dataset", "claim", "edit", "edit_info")}) + "\n")
    t1 = time.time()
    sscores = pipeline.score_records(scorer, seeded, os.path.join(OUT, "progress-seeded.jsonl"))
    t_seed = time.time() - t1
    pipeline.write_jsonl(os.path.join(OUT, "seeded-scores.jsonl"), sscores, open_new)
    res = pipeline.analyse(base, sscores, data.DATASETS, n_boot=2000, boot_seed=0)
    res["timing"] = {"base_claims": len(base), "base_seconds": round(t_base, 1), "seeded_claims": len(sscores),
                     "seeded_seconds": round(t_seed, 1), "device": scorer.device,
                     "chunks_base": sum(b["n_chunks"] for b in base), "chunks_seeded": sum(s["n_chunks"] for s in sscores)}
    with open_new(os.path.join(OUT, "summary.json")) as f:
        json.dump(res, f, indent=1)
    print(json.dumps({"avg_bacc": res["avg_bacc"], "gap": res["primary_gap"], "ci": res["primary_gap_ci95"], "timing": res["timing"]}))


if __name__ == "__main__":
    main()
