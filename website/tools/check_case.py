"""Check a case exported from the bench against the sealed score files.

Usage, from the repository root: python3 website/tools/check_case.py <exported.json>
Exit 0 when every record, decision, count, claim id and the data hash match; exit 1 otherwise.
A case exported with "includes_rejected_source": true also lists the AMENDMENT-2 edits of supported
claims the checker had rejected; they are checked against their own score file.
"""
import hashlib
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SCORES = {"base": "results/test/base-scores.jsonl", "seeded": "results/test/seeded-scores-s0.jsonl"}
REJECTED = "results/test-amendment-2/seeded-rejected-scores-s0.jsonl"
KINDS = {"seeded": "seeded error", "rejected": "seeded error, rejected source"}


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main(path):
    problems = []
    case_file = json.load(open(path))
    for key in ("schema", "package_version", "data_sha256", "claim_ids", "case", "counts", "source_files"):
        if key not in case_file:
            problems.append(f"missing field {key}")
    if problems:
        return problems

    data_paths = [os.path.join(ROOT, "website", d, "data.json") for d in ("dist", "public")]
    data_path = next((p for p in data_paths if os.path.exists(p)), None)
    if data_path is None:
        problems.append("no website/dist/data.json or website/public/data.json to compare the hash with")
    elif json.load(open(data_path))["data_sha256"] != case_file["data_sha256"]:
        problems.append("data_sha256 differs from the site's data.json")

    for rel, digest in case_file["source_files"].items():
        full = os.path.join(ROOT, rel)
        if not os.path.exists(full):
            problems.append(f"source file {rel} not found")
        elif sha256(full) != digest:
            problems.append(f"source file {rel} changed since the export")

    claims = {c["id"] for c in json.load(open(os.path.join(ROOT, "claims.json")))["claims"]}
    problems += [f"claim id {c} not in claims.json" for c in case_file["claim_ids"] if c not in claims]

    case = case_file["case"]
    files = dict(SCORES)
    if case.get("includes_rejected_source") is True:
        files["rejected"] = REJECTED
    rows = {}
    for kind, rel in files.items():
        with open(os.path.join(ROOT, rel)) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    rows[r["uid"]] = (kind, r)

    threshold = case["threshold"]
    if threshold != 0.5:
        problems.append(f"threshold {threshold} is not the paper's 0.5")
    counts = {"natural_caught": 0, "natural_n": 0, "seeded_caught": 0, "seeded_n": 0}
    if "rejected" in files:
        counts.update({"rejected_source_caught": 0, "rejected_source_n": 0})
    for rec in case["records"]:
        hit = rows.get(rec["uid"])
        if hit is None:
            problems.append(f"{rec['uid']}: not in the score files")
            continue
        kind, src = hit
        if src["dataset"] != case["dataset"] or src["cluster"] != case["cluster"]:
            problems.append(f"{rec['uid']}: belongs to another document")
        if src["score"] != rec["score"]:
            problems.append(f"{rec['uid']}: score {rec['score']} differs from {src['score']}")
        decision = "rejected" if src["score"] <= threshold else "accepted"
        if rec["decision"] != decision:
            problems.append(f"{rec['uid']}: decision {rec['decision']} should be {decision}")
        expected_kind = KINDS.get(kind) or ("natural error" if src["label"] == 0 else "supported claim")
        if rec["kind"] != expected_kind:
            problems.append(f"{rec['uid']}: kind {rec['kind']} should be {expected_kind}")
        if kind in KINDS and rec["edit"] != src["edit"]:
            problems.append(f"{rec['uid']}: edit {rec['edit']} should be {src['edit']}")
        if expected_kind == "natural error":
            counts["natural_n"] += 1
            counts["natural_caught"] += decision == "rejected"
        elif expected_kind == "seeded error":
            counts["seeded_n"] += 1
            counts["seeded_caught"] += decision == "rejected"
        elif kind == "rejected":
            counts["rejected_source_n"] += 1
            counts["rejected_source_caught"] += decision == "rejected"

    whole = sorted(uid for uid, (_, r) in rows.items() if r["dataset"] == case["dataset"] and r["cluster"] == case["cluster"])
    if sorted(rec["uid"] for rec in case["records"]) != whole:
        problems.append(f"the case lists {len(case['records'])} records; the score files hold {len(whole)} for this document")
    for key, value in counts.items():
        if case_file["counts"].get(key) != value:
            problems.append(f"count {key} is {case_file['counts'].get(key)}, recomputed {value}")
    return problems


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    found = main(sys.argv[1])
    for p in found:
        print("FAIL", p)
    print("case check", "FAIL" if found else "PASS")
    sys.exit(1 if found else 0)
