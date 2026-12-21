"""Compare every field in dist/data.json back to claims.json and results/, and every number in a
[data-claim] element of dist/index.html to that claim's display values. Exit 1 on any difference."""
import hashlib
import json
import os
import re
import sys
from html.parser import HTMLParser

PKG = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DIST = os.path.join(os.path.dirname(__file__), "..", "dist")
NUMBER = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?(?:e-?\d+)?")


def load(rel):
    with open(os.path.join(PKG, rel)) as f:
        return json.load(f)


def rows(rel):
    with open(os.path.join(PKG, rel)) as f:
        return [json.loads(line) for line in f if line.strip()]


class ClaimText(HTMLParser):
    """Collects the text inside each element that carries data-claim, nested tags included."""

    def __init__(self):
        super().__init__()
        self.stack, self.found = [], []

    def handle_starttag(self, tag, attrs):
        claim = dict(attrs).get("data-claim")
        self.stack.append([tag, claim, []])

    def handle_endtag(self, tag):
        while self.stack:
            t, claim, text = self.stack.pop()
            if claim:
                self.found.append((claim, "".join(text)))
            if self.stack:
                self.stack[-1][2].extend(text)
            if t == tag:
                break

    def handle_data(self, data):
        if self.stack:
            self.stack[-1][2].append(data)


def main():
    problems = []
    data = json.load(open(os.path.join(DIST, "data.json")))
    claims = {c["id"]: c for c in load("claims.json")["claims"]}
    for c in data["claims"]:
        src = claims.get(c["id"])
        if not src:
            problems.append(f"claim {c['id']} not in claims.json")
        elif src["text"] != c["text"] or src["display_values"] != c["display_values"]:
            problems.append(f"claim {c['id']} differs from claims.json")
    if len(data["claims"]) != len(claims):
        problems.append("data.json does not carry every claim")

    body = {k: v for k, v in data.items() if k != "data_sha256"}
    if hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() != data["data_sha256"]:
        problems.append("data_sha256 does not match the data")

    summary = load("results/test-amendment-1/summary.json")["seeds"]["0"]
    per = load("results/extension-validation.json")["recomputed"]["per_dataset"]
    repro = load("results/test-amendment-1/reproduction.json")
    for d in data["datasets"]:
        g = data["gaps"][d]
        if (g["gap"], g["ci"], g["natural_n"], g["seeded_n"]) != (per[d]["gap"], per[d]["gap_ci95"], per[d]["natural_n"], per[d]["seeded_n"]):
            problems.append(f"gaps.{d} differs from extension-validation.json")
        for k, v in data["recall"][d].items():
            if summary["datasets"][d][k] != v:
                problems.append(f"recall.{d}.{k} differs from summary.json")
    for d, v in data["reproduction"].items():
        if (v["ours"], v["reported"]) != (repro[d]["ours"], repro[d]["reported"]):
            problems.append(f"reproduction.{d} differs from reproduction.json")
    if (data["primary"]["gap"], data["primary"]["ci"]) != (summary["primary_gap"], summary["primary_gap_ci95"]):
        problems.append("primary differs from summary.json")
    if (data["natural_weighted"]["gap"], data["natural_weighted"]["ci"]) != (summary["gap_natural"], summary["gap_natural_ci95"]):
        problems.append("natural_weighted differs from summary.json")
    for t, v in data["types"].items():
        if (v["n"], v["recall"]) != (summary["types"][t]["n"], summary["types"][t]["recall"]):
            problems.append(f"types.{t} differs from summary.json")
    for rel, digest in data["sources"].items():
        if hashlib.sha256(open(os.path.join(PKG, rel), "rb").read()).hexdigest() != digest:
            problems.append(f"source {rel} changed after the build")

    base = [[r["uid"], data["datasets"].index(r["dataset"]), r["cluster"], r["label"], r["score"]] for r in rows("results/test/base-scores.jsonl")]
    seeded = [[r["uid"], data["datasets"].index(r["dataset"]), r["cluster"], data["edits"].index(r["edit"]), r["source_uid"], r["score"]] for r in rows("results/test/seeded-scores-s0.jsonl")]
    if data["base"] != base:
        problems.append("base records differ from results/test/base-scores.jsonl")
    if data["seeded"] != seeded:
        problems.append("seeded records differ from results/test/seeded-scores-s0.jsonl")
    rejected = [[r["uid"], data["datasets"].index(r["dataset"]), r["cluster"], data["edits"].index(r["edit"]), r["source_uid"], r["score"]] for r in rows("results/test-amendment-2/seeded-rejected-scores-s0.jsonl")]
    if data.get("rejected") != rejected:
        problems.append("rejected-source records differ from results/test-amendment-2/seeded-rejected-scores-s0.jsonl")
    # the rejected-source catch rates the bench computes must equal claim C18
    c18 = [v for v in claims["C18"]["display_values"] if v.endswith("%")]
    for i, d in enumerate(data["datasets"]):
        rs = [r[5] for r in data["rejected"] if r[1] == i]
        if f"{100 * sum(x <= data['threshold'] for x in rs) / len(rs):.1f}%" != c18[i]:
            problems.append(f"rejected-source recall for {d} does not match C18")

    parser = ClaimText()
    parser.feed(open(os.path.join(DIST, "index.html"), encoding="utf-8").read())
    if not parser.found:
        problems.append("index.html has no [data-claim] element")
    for cid, text in parser.found:
        if cid not in claims:
            problems.append(f"index.html cites unknown claim {cid}")
            continue
        allowed = {v.lstrip("+-").replace(",", "").rstrip("%") for v in claims[cid]["display_values"]}
        for tok in NUMBER.findall(text):
            if tok.lstrip("+-").replace(",", "") not in allowed:
                problems.append(f"index.html [data-claim={cid}] shows {tok}, not among its display values")

    for p in problems:
        print("FAIL", p)
    print(f"projection check: {len(parser.found)} claim-tagged elements, {len(data['base'])} base, {len(data['seeded'])} seeded and {len(data['rejected'])} rejected-source records:", "FAIL" if problems else "PASS")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
