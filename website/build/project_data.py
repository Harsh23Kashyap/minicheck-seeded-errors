"""Write public/data.json from validated results only. Fails if a validation did not pass or its input hash changed."""
import hashlib
import json
import os

PKG = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(os.path.dirname(__file__), "..", "public", "data.json")
DATASETS = ["AggreFact-CNN", "AggreFact-XSum", "WiCE"]
EDITS = ["number", "date", "entity", "negation"]
# Seed 0 is the sealed primary edit draw (PROTOCOL.md); the application shows its records only.
SCORE_FILES = {"base": "results/test/base-scores.jsonl", "seeded": "results/test/seeded-scores-s0.jsonl"}
# AMENDMENT-2: seed-0 edits of the supported claims the checker had rejected (the unfiltered construction).
REJECTED_FILE = "results/test-amendment-2/seeded-rejected-scores-s0.jsonl"


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def load(rel):
    with open(os.path.join(PKG, rel)) as f:
        return json.load(f)


def rows(rel):
    with open(os.path.join(PKG, rel)) as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    # Projected files must match every validation's hash; other drifted inputs are printed, not hidden.
    projected = set(SCORE_FILES.values()) | {REJECTED_FILE, "results/test-amendment-1/summary.json", "results/test-amendment-1/reproduction.json", "claims.json"}
    validations = sorted(f for f in os.listdir(os.path.join(PKG, "results")) if f.endswith("-validation.json"))
    assert validations, "no validation results"
    for name in validations:
        rec = load(os.path.join("results", name))
        assert rec["passed"] is True, f"{name} did not pass"
        for rel, digest in rec["inputs"].items():
            if rel.startswith("cache "):
                # a shared-cache file outside the package (AMENDMENT-5 inputs); the site does not project it
                assert rel not in projected
                print(f"note: {rel} is outside the package and is not projected")
                continue
            path = os.path.join(PKG, rel)
            if not os.path.exists(path) and rel.startswith("private/") and rel not in projected:
                # A publication copy can omit licensed/private text, but only
                # when its historical input hash is explicitly recorded.
                exclusions = load("PUBLICATION_EXCLUSIONS.json")
                assert exclusions.get("schema") == 1 and exclusions.get("scope") == "private-inputs-not-projected"
                entry = exclusions.get("inputs", {}).get(rel, {})
                assert entry.get("original_sha256") == digest, f"unrecorded private input: {rel}"
                print(f"note: {rel} withheld from source release; this validation is not independently rerun")
                continue
            same = sha256(path) == digest
            assert same or rel not in projected, f"{rel} changed after {name}"
            if not same:
                print(f"note: {rel} changed after {name}; the site does not project it")
    ext = load("results/extension-validation.json")
    for rel in SCORE_FILES.values():
        assert rel in ext["inputs"], f"{rel} is not an input of extension-validation.json"
    assert REJECTED_FILE in load("results/amendment-2-validation.json")["inputs"], f"{REJECTED_FILE} is not an input of amendment-2-validation.json"

    claims = load("claims.json")["claims"]
    summary = load("results/test-amendment-1/summary.json")["seeds"]["0"]
    repro = load("results/test-amendment-1/reproduction.json")
    per = ext["recomputed"]["per_dataset"]

    data = {
        "schema": 1,
        "package_version": "1.0.0",
        "claims": [{k: c[k] for k in ("id", "text", "display_values")} for c in claims],
        "threshold": 0.5,
        "datasets": DATASETS,
        "edits": EDITS,
        "gaps": {d: {"gap": per[d]["gap"], "ci": per[d]["gap_ci95"], "natural_n": per[d]["natural_n"], "seeded_n": per[d]["seeded_n"]} for d in DATASETS},
        "recall": {d: {k: summary["datasets"][d][k] for k in ("n_unsupported", "natural_recall", "seeded_n", "seeded_recall", "true_misses", "mills_estimated_misses")} for d in DATASETS},
        "primary": {"gap": summary["primary_gap"], "ci": summary["primary_gap_ci95"]},
        "natural_weighted": {"gap": summary["gap_natural"], "ci": summary["gap_natural_ci95"]},
        "types": {t: {"n": summary["types"][t]["n"], "recall": summary["types"][t]["recall"]} for t in EDITS},
        "reproduction": {d: {"ours": repro[d]["ours"], "reported": repro[d]["reported"]} for d in DATASETS + ["mean"]},
        "sources": {rel: sha256(os.path.join(PKG, rel)) for rel in sorted(set(SCORE_FILES.values()) | {REJECTED_FILE, "results/amendment-2-validation.json", "results/test-amendment-1/summary.json", "results/test-amendment-1/reproduction.json", "results/extension-validation.json", "claims.json"})},
    }
    # Records keep the score files' own fields; claim and document text is never published (AggreFact carries no licence).
    data["base"] = [[r["uid"], DATASETS.index(r["dataset"]), r["cluster"], r["label"], r["score"]] for r in rows(SCORE_FILES["base"])]
    data["seeded"] = [[r["uid"], DATASETS.index(r["dataset"]), r["cluster"], EDITS.index(r["edit"]), r["source_uid"], r["score"]] for r in rows(SCORE_FILES["seeded"])]
    data["rejected"] = [[r["uid"], DATASETS.index(r["dataset"]), r["cluster"], EDITS.index(r["edit"]), r["source_uid"], r["score"]] for r in rows(REJECTED_FILE)]
    body = json.dumps(data, sort_keys=True)
    data["data_sha256"] = hashlib.sha256(body.encode()).hexdigest()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(data, f, separators=(",", ":"))
    print("wrote", os.path.relpath(OUT, PKG), len(data["base"]), "base rows,", len(data["seeded"]), "seeded rows,", len(data["rejected"]), "rejected-source rows")


if __name__ == "__main__":
    main()
