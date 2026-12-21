"""Rewrite results/extension-run.json for AMENDMENT-5 after its launcher has ended.

Reads the stage receipts in results/test-amendment-5-receipts/ (times and exit codes come from them),
lists every AMENDMENT-5 output, counts receipts, and keeps the previous record whole under
earlier_record. Refuses to run before the analysis receipt exists or if any seal is broken.
"""
import datetime
import glob
import gzip
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "../../toolkit")
from prt.integrity import check_seal  # noqa: E402

SEALS = ("results/freeze.json", "results/freeze-amendment-1.json", "results/freeze-amendment-2.json",
         "results/freeze-amendment-3.json", "results/freeze-amendment-4.json", "results/freeze-amendment-5.json")
REC = "results/test-amendment-5-receipts"
COMMAND = ("cd . && "
           "bash scripts/amendment5_launch.sh >> results/logs/amendment-5-launch.log 2>&1 "
           "(each scoring stage: cd ../../toolkit && PRT_HEAVY_GB=10 "
           "RECEIPT_TIMEOUT=7200 python3 -m prt heavy -- environment/.venv/bin/python scripts/receipt.py <receipt> -- "
           "environment/.venv/bin/python scripts/amendment5_score.py --stage base | --stage seed --seed N; then "
           "environment/.venv/bin/python scripts/receipt.py <receipt> -- environment/.venv/bin/python "
           "scripts/analyse_amendment4.py --in results/test-amendment-5 --out results/test-amendment-5-analysis)")


def iso(t):
    return datetime.datetime.fromtimestamp(t).astimezone().isoformat(timespec="seconds")


def rel_files(d):
    return sorted(os.path.relpath(p, ROOT) for p in glob.glob(os.path.join(ROOT, d, "*")) if os.path.isfile(p))


def main():
    for s in SEALS:
        changed = check_seal(ROOT, s)
        if changed:
            sys.exit(f"{s} broken: " + "; ".join(changed))
    receipts = rel_files(REC)
    if not any(os.path.basename(r).startswith("analyse-") for r in receipts):
        sys.exit("no analysis receipt: the AMENDMENT-5 run has not ended")
    detail, starts, ends, codes = {}, [], [], []
    for r in receipts:
        with gzip.open(os.path.join(ROOT, r)) as f:
            rec = json.load(f)
        end = os.path.getmtime(os.path.join(ROOT, r))
        starts.append(end - float(rec["seconds"]))
        ends.append(end)
        codes.append(rec["returncode"])
        detail[os.path.basename(r).replace(".json.gz", "")] = {"receipt": r, "exit_code": rec["returncode"],
                                                                 "timed_out": rec["timed_out"], "seconds": rec["seconds"]}
    path = os.path.join(ROOT, "results/extension-run.json")
    earlier = json.load(open(path))
    rc = 0 if all(c == 0 for c in codes) else next(c for c in codes if c != 0)
    outputs = (rel_files("results/test-amendment-5") + rel_files("results/test-amendment-5-analysis") + receipts +
               ["results/logs/amendment-5-launch.log", "results/freeze-amendment-5.json", "AMENDMENT-5.md"])
    record = {"ran": True,
              "label": "AMENDMENT-5 (sealed in results/freeze-amendment-5.json): the AMENDMENT-4 within-document design on the full "
                       "public AggreFact release run to the end in a new folder; 2,020 cohort rows and five edit seeds rescored",
              "command": COMMAND, "started": iso(min(starts)), "finished": iso(max(ends)), "exit_code": rc,
              "outputs": outputs, "receipts": earlier.get("receipts", 0) + len(receipts),
              "receipts_detail": dict(earlier.get("receipts_detail", {}), **{f"AMENDMENT-5 {k}": v for k, v in detail.items()}),
              "notes": ["AMENDMENT-4 (results/test-amendment-4/) stopped during seed 2 on 11 Dec with no receipt; its partial files are "
                        "kept unedited and used only for the same-checkpoint checks a4-base-check.json and a4-seed-check-s0/s1.json."],
              "earlier_record": earlier}
    if rc != 0:
        record["failure_kept"] = True
    tmp = path + ".tmp"
    with open(tmp, "x") as f:
        json.dump(record, f, indent=1)
    os.replace(tmp, path)
    print(json.dumps({k: record[k] for k in ("started", "finished", "exit_code", "receipts")}))


if __name__ == "__main__":
    main()
