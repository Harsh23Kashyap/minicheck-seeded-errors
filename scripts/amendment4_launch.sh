#!/bin/bash
# AMENDMENT-4: scoring through prt heavy, then the light analysis, each under its own receipt.
set -u
PKG=.
TK=../../toolkit
PY=$PKG/environment/.venv/bin/python
echo "launch $(date +%Y-%m-%dT%H:%M:%S%z)"
cd "$TK" && PRT_HEAVY_GB=10 RECEIPT_TIMEOUT=36000 python3 -m prt heavy -- "$PY" "$PKG/scripts/receipt.py" "$PKG/results/test-amendment-4-score-receipt.json.gz" -- "$PY" "$PKG/scripts/amendment4_score.py"
rc=$?
echo "score exit $rc $(date +%Y-%m-%dT%H:%M:%S%z)"
if [ "$rc" -ne 0 ]; then exit "$rc"; fi
cd "$PKG" && "$PY" scripts/receipt.py results/test-amendment-4-analyse-receipt.json.gz -- "$PY" scripts/analyse_amendment4.py
rc=$?
echo "analyse exit $rc $(date +%Y-%m-%dT%H:%M:%S%z)"
exit "$rc"
