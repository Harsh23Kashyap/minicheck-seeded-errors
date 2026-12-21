#!/bin/bash
# Clean rerun, attempt 2. Attempt 1 (scripts/rerun_launch.sh, 9 Dec 13:54) ended at its first step:   uv could not resolve files.pythonhosted.org during the 15:50 network outage (env build exit 1,   results/logs/rerun-launch.log). Same steps, new paths, because attempt 1's paths are kept as they are.   Start detached; it logs to results/logs/rerun-2-launch.log and writes results/rerun.json at the end.
set -u
PKG=.
TK=../../toolkit
LOG=$PKG/results/logs/rerun-2-launch.log
EMPTY=$PKG/private/rerun-2-empty-cache
VENV=$PKG/environment/.venv-rerun-2
OUT=results/rerun-2/test
PRIV=private/rerun-2
RECEIPT=$PKG/results/rerun-2-receipt.json.gz
echo "launch $(date '+%Y-%m-%dT%H:%M:%S%z') pid $$" >> "$LOG"
for p in "$EMPTY" "$VENV" "$PKG/results/rerun-2" "$PKG/$PRIV" "$RECEIPT" "$PKG/results/rerun.json" "$PKG/results/rerun-validation.json"; do
  if [ -e "$p" ]; then echo "refusing: $p exists" >> "$LOG"; exit 2; fi
done
mkdir -p "$EMPTY"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 UV_NO_CACHE=1 UV_HTTP_RETRIES=10
export HF_HOME=$EMPTY/hf TORCH_HOME=$EMPTY/torch XDG_CACHE_HOME=$EMPTY/xdg RECEIPT_TIMEOUT=28800
# fresh environment from the sealed lockfile, no uv cache (an environment build, so it goes through the heavy queue)
cd "$TK" && PRT_HEAVY_GB=2 UV_PROJECT_ENVIRONMENT=$VENV python3 -m prt heavy -- \
  uv sync --frozen --no-cache -p 3.12 --project "$PKG/environment" >> "$LOG" 2>&1
erc=$?
echo "env build exit $erc at $(date '+%Y-%m-%dT%H:%M:%S%z')" >> "$LOG"
if [ "$erc" -ne 0 ]; then exit "$erc"; fi
"$VENV/bin/python" -B -c "import sys, torch, transformers, spacy; print('env', sys.version.split()[0], torch.__version__, transformers.__version__, spacy.__version__)" >> "$LOG" 2>&1
cd "$TK" && PRT_HEAVY_GB=12 python3 -m prt heavy -- \
  "$VENV/bin/python" -B "$PKG/scripts/receipt.py" "$RECEIPT" -- \
  "$VENV/bin/python" -B "$PKG/scripts/rerun_clean.py" --out "$OUT" --private "$PRIV" >> "$LOG" 2>&1
rc=$?
echo "rerun exit $rc at $(date '+%Y-%m-%dT%H:%M:%S%z')" >> "$LOG"
# a crashed rerun is a failed attempt, not a non-match: keep its logs and do not write results/rerun.json
if [ "$rc" -ne 0 ]; then echo "compare skipped: rerun did not finish" >> "$LOG"; exit "$rc"; fi
cd "$PKG" && "$PKG/environment/.venv/bin/python" -B validate/compare_rerun.py --rerun "$OUT" --rerun-summary "$OUT-amendment-1" \
  --rerun-private "$PRIV" --receipt results/rerun-2-receipt.json.gz --launcher scripts/rerun_launch_2.sh \
  --launch-log results/logs/rerun-2-launch.log --prior-log results/logs/rerun-launch.log >> "$LOG" 2>&1
echo "compare exit $? at $(date '+%Y-%m-%dT%H:%M:%S%z')" >> "$LOG"
# the second implementation also checks the rerun's own outputs (identities, counts, endpoints, planted corruptions)
cd "$PKG" && "$PKG/environment/.venv/bin/python" -B validate/validate_extension.py --scores "$OUT" --summary "$OUT-amendment-1" \
  --out results/rerun-validation.json >> "$LOG" 2>&1
echo "rerun validation exit $? at $(date '+%Y-%m-%dT%H:%M:%S%z')" >> "$LOG"
