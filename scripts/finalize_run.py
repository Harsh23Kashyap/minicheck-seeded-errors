"""Write results/extension-run.json from the sealed run's receipt, after the run has ended.

Usage: python3 scripts/finalize_run.py [--out results/test] [--receipt results/test-receipt.json.gz] [--amendment AMENDMENT-1.md --amendment-command "..."]
Refuses to overwrite an existing record. Times come from the receipt (written when the run ends)
because the launch log's exit and end lines were expanded at launch time and are not reliable.
"""
import argparse
import datetime
import gzip
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "../../toolkit")
from prt.integrity import check_seal, open_new  # noqa: E402

COMMAND = ("cd ../../toolkit && python3 -m prt heavy -- "
           "./environment/.venv/bin/python "
           "./scripts/receipt.py "
           "./results/test-receipt.json.gz -- "
           "./environment/.venv/bin/python "
           "./scripts/run_test.py")


def iso(t):
    return datetime.datetime.fromtimestamp(t).astimezone().isoformat(timespec="seconds")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/test")
    ap.add_argument("--receipt", default="results/test-receipt.json.gz")
    ap.add_argument("--command", default=COMMAND)
    ap.add_argument("--amendment", default=None, help="e.g. AMENDMENT-1.md")
    ap.add_argument("--amendment-out", default="results/test-amendment-1")
    ap.add_argument("--amendment-receipt", default="results/test-amendment-1-receipt.json.gz")
    ap.add_argument("--amendment-command", default=None)
    a = ap.parse_args()
    rpath = os.path.join(ROOT, a.receipt)
    if not os.path.exists(rpath):
        sys.exit(f"no receipt at {a.receipt}: the run has not ended")
    changed = check_seal(ROOT)
    if changed:
        sys.exit("sealed files changed: " + "; ".join(changed))
    with gzip.open(rpath) as f:
        rec = json.load(f)
    finished = os.path.getmtime(rpath)
    started = finished - float(rec["seconds"])
    odir = os.path.join(ROOT, a.out)
    outs = sorted(os.path.join(a.out, n) for n in os.listdir(odir)) if os.path.isdir(odir) else []
    rc = rec["returncode"]
    record = {"ran": True, "command": a.command, "started": iso(started), "finished": iso(finished),
              "exit_code": rc, "timed_out": rec["timed_out"], "outputs": outs + [a.receipt], "receipts": 1}
    if rc != 0:
        record["failure_kept"] = True
        record["stderr_tail"] = rec["stderr"][-2000:]
    if a.amendment:
        apath = os.path.join(ROOT, a.amendment_receipt)
        with gzip.open(apath) as f:
            arec = json.load(f)
        afin = os.path.getmtime(apath)
        adir = os.path.join(ROOT, a.amendment_out)
        aouts = sorted(os.path.join(a.amendment_out, n) for n in os.listdir(adir))
        record["amendment"] = {"file": a.amendment, "command": a.amendment_command, "started": iso(afin - float(arec["seconds"])),
                               "finished": iso(afin), "exit_code": arec["returncode"], "outputs": aouts + [a.amendment_receipt]}
        record["outputs"] += aouts + [a.amendment_receipt]
        record["receipts"] = 2
    with open_new(os.path.join(ROOT, "results/extension-run.json")) as f:
        json.dump(record, f, indent=1)
    print(json.dumps({k: record[k] for k in ("started", "finished", "exit_code", "timed_out")}))
    summ = os.path.join(ROOT, a.amendment_out if a.amendment else a.out, "summary.json")
    if os.path.exists(summ):
        s = json.load(open(summ))
        first = s["seeds"][str(s["primary_seed"])]
        print(json.dumps({"primary_gap": first["primary_gap"], "ci95": first["primary_gap_ci95"]}))


if __name__ == "__main__":
    main()
