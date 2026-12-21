#!/bin/bash
# Clean rerun of the AMENDMENT-2 steps (judge, score, analysis) in a fresh environment, into results/rerun-4/.   Start detached; it logs to results/logs/rerun-4-launch.log and writes results/rerun-amendment-2.json at the end.   Each step runs the sealed script unchanged through scripts/rerun_amendment2.py (output paths redirected).
set -u
PKG=.
TK=../../toolkit
LOG=$PKG/results/logs/rerun-4-launch.log
EMPTY=$PKG/private/rerun-4-empty-cache
VENV=$PKG/environment/.venv-rerun-4
OUT=results/rerun-4/test-amendment-2
PRIV=private/rerun-4
R_JUDGE=$PKG/results/rerun-4-judge-receipt.json.gz
R_SCORE=$PKG/results/rerun-4-score-receipt.json.gz
R_ANA=$PKG/results/rerun-4-analyse-receipt.json.gz
echo "launch $(date '+%Y-%m-%dT%H:%M:%S%z') pid $$" >> "$LOG"
for p in "$EMPTY" "$VENV" "$PKG/results/rerun-4" "$PKG/$PRIV" "$R_JUDGE" "$R_SCORE" "$R_ANA" "$PKG/results/rerun-amendment-2.json" "$PKG/results/rerun-amendment-2-validation.json"; do
  if [ -e "$p" ]; then echo "refusing: $p exists" >> "$LOG"; exit 2; fi
done
mkdir -p "$EMPTY"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 UV_NO_CACHE=1 UV_HTTP_RETRIES=10
export HF_HOME=$EMPTY/hf TORCH_HOME=$EMPTY/torch XDG_CACHE_HOME=$EMPTY/xdg RECEIPT_TIMEOUT=28800
cd "$TK" && PRT_HEAVY_GB=2 UV_PROJECT_ENVIRONMENT=$VENV python3 -m prt heavy -- \
  uv sync --frozen --no-cache -p 3.12 --project "$PKG/environment" >> "$LOG" 2>&1
erc=$?
echo "env build exit $erc at $(date '+%Y-%m-%dT%H:%M:%S%z')" >> "$LOG"
if [ "$erc" -ne 0 ]; then exit "$erc"; fi
"$VENV/bin/python" -B -c "import sys, torch, transformers, spacy; print('env', sys.version.split()[0], torch.__version__, transformers.__version__, spacy.__version__)" >> "$LOG" 2>&1
step() {  # step <receipt> <GB> <name>
  cd "$TK" && PRT_HEAVY_GB=$2 python3 -m prt heavy -- \
    "$VENV/bin/python" -B "$PKG/scripts/receipt.py" "$1" -- \
    "$VENV/bin/python" -B "$PKG/scripts/rerun_amendment2.py" "$3" --out "$OUT" --private "$PRIV" >> "$LOG" 2>&1
  rc=$?
  echo "$3 exit $rc at $(date '+%Y-%m-%dT%H:%M:%S%z')" >> "$LOG"
  # a crashed step is a failed attempt, not a non-match: keep its logs and do not write the rerun record
  if [ "$rc" -ne 0 ]; then echo "compare skipped: $3 did not finish" >> "$LOG"; exit "$rc"; fi
}
step "$R_JUDGE" 6 judge
step "$R_SCORE" 10 score
cd "$PKG" && "$VENV/bin/python" -B "$PKG/scripts/receipt.py" "$R_ANA" -- \
  "$VENV/bin/python" -B "$PKG/scripts/rerun_amendment2.py" analyse --out "$OUT" --private "$PRIV" >> "$LOG" 2>&1
rc=$?
echo "analyse exit $rc at $(date '+%Y-%m-%dT%H:%M:%S%z')" >> "$LOG"
if [ "$rc" -ne 0 ]; then echo "compare skipped: analyse did not finish" >> "$LOG"; exit "$rc"; fi
cd "$PKG" && "$PKG/environment/.venv/bin/python" -B validate/compare_rerun_amendment2.py --rerun "$OUT" \
  --receipts results/rerun-4-judge-receipt.json.gz results/rerun-4-score-receipt.json.gz results/rerun-4-analyse-receipt.json.gz \
  --rerun-private "$PRIV" --launcher scripts/rerun_launch_4.sh --launch-log results/logs/rerun-4-launch.log --prior-log results/logs/rerun-3-launch.log >> "$LOG" 2>&1
echo "compare exit $? at $(date '+%Y-%m-%dT%H:%M:%S%z')" >> "$LOG"
# the second implementation also checks the rerun's own outputs
cd "$PKG" && "$PKG/environment/.venv/bin/python" -B validate/validate_amendment2.py --a2 "$OUT" \
  --out results/rerun-amendment-2-validation.json >> "$LOG" 2>&1
echo "rerun validation exit $? at $(date '+%Y-%m-%dT%H:%M:%S%z')" >> "$LOG"
