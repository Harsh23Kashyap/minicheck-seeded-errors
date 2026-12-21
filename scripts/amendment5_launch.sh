#!/bin/bash
# AMENDMENT-5 launcher: one prt heavy process and receipt per scoring stage, then the sealed analysis; finished stages are skipped.
set -u
PKG=.
TK=../../toolkit
PY=$PKG/environment/.venv/bin/python
OUT=$PKG/results/test-amendment-5
REC=$PKG/results/test-amendment-5-receipts
mkdir -p "$REC"
echo "launch $(date +%Y-%m-%dT%H:%M:%S%z) pid $$"

receipt_for() {
  local k=1
  while [ -e "$REC/$1-attempt$k.json.gz" ]; do k=$((k + 1)); done
  echo "$REC/$1-attempt$k.json.gz"
}

run_stage() {
  local name=$1 done_file=$2; shift 2
  if [ -e "$done_file" ]; then echo "$name skipped (output exists) $(date +%Y-%m-%dT%H:%M:%S%z)"; return 0; fi
  local r; r=$(receipt_for "$name")
  echo "$name start $(date +%Y-%m-%dT%H:%M:%S%z) receipt ${r#$PKG/}"
  (cd "$TK" && PRT_HEAVY_GB=10 RECEIPT_TIMEOUT=7200 python3 -m prt heavy -- "$PY" "$PKG/scripts/receipt.py" "$r" -- "$PY" "$PKG/scripts/amendment5_score.py" "$@")
  local rc=$?
  echo "$name exit $rc $(date +%Y-%m-%dT%H:%M:%S%z)"
  return $rc
}

run_stage base "$OUT/a4-base-check.json" --stage base || exit 1
for s in 0 1 2 3 4; do
  run_stage "seed$s" "$OUT/seeded-scores-s$s.jsonl" --stage seed --seed "$s" || exit 1
done
echo "score exit 0 $(date +%Y-%m-%dT%H:%M:%S%z)"
if [ -e "$PKG/results/test-amendment-5-analysis/analysis.json" ]; then echo "analyse skipped (output exists)"; exit 0; fi
r=$(receipt_for analyse)
cd "$PKG" && "$PY" scripts/receipt.py "$r" -- "$PY" scripts/analyse_amendment4.py --in results/test-amendment-5 --out results/test-amendment-5-analysis
rc=$?
echo "analyse exit $rc $(date +%Y-%m-%dT%H:%M:%S%z) receipt ${r#$PKG/}"
exit "$rc"
