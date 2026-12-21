#!/bin/bash
# Clean rerun: fresh venv, caches off, every method and control into results/rerun/, then the comparison.;  Start detached; it logs to results/logs/rerun-launch.log and writes results/rerun.json at the end.
set -u
PKG=.
TK=../../toolkit
LOG=$PKG/results/logs/rerun-launch.log
EMPTY=$PKG/private/rerun-empty-cache
echo "launch $(date '+%Y-%m-%dT%H:%M:%S%z') pid $$" >> "$LOG"
if [ -e "$EMPTY" ] || [ -e "$PKG/results/rerun" ]; then echo "refusing: $EMPTY or results/rerun exists" >> "$LOG"; exit 2; fi
mkdir -p "$EMPTY"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 UV_NO_CACHE=1
export HF_HOME=$EMPTY/hf TORCH_HOME=$EMPTY/torch XDG_CACHE_HOME=$EMPTY/xdg RECEIPT_TIMEOUT=18000
# fresh environment from the lockfile, no uv cache (an environment build, so it goes through the heavy queue)
if [ -e "$PKG/environment/.venv-rerun" ]; then echo "refusing: environment/.venv-rerun exists" >> "$LOG"; exit 2; fi
cd "$TK" && PRT_HEAVY_GB=2 UV_PROJECT_ENVIRONMENT=$PKG/environment/.venv-rerun python3 -m prt heavy -- \
  uv sync --frozen --no-cache -p 3.12 --project "$PKG/environment" >> "$LOG" 2>&1
erc=$?
echo "env build exit $erc at $(date '+%Y-%m-%dT%H:%M:%S%z')" >> "$LOG"
if [ "$erc" -ne 0 ]; then exit "$erc"; fi
"$PKG/environment/.venv-rerun/bin/python" -B -c "import sys, torch, transformers, spacy; print('env', sys.version.split()[0], torch.__version__, transformers.__version__, spacy.__version__)" >> "$LOG" 2>&1
cd "$TK" && PRT_HEAVY_GB=12 python3 -m prt heavy -- \
  "$PKG/environment/.venv-rerun/bin/python" -B "$PKG/scripts/receipt.py" "$PKG/results/rerun-receipt.json.gz" -- \
  "$PKG/environment/.venv-rerun/bin/python" -B "$PKG/scripts/rerun_clean.py" >> "$LOG" 2>&1
rc=$?
echo "rerun exit $rc at $(date '+%Y-%m-%dT%H:%M:%S%z')" >> "$LOG"
# a crashed rerun is a failed attempt, not a non-match: keep its logs and do not write results/rerun.json
if [ "$rc" -ne 0 ]; then echo "compare skipped: rerun did not finish" >> "$LOG"; exit "$rc"; fi
cd "$PKG" && "$PKG/environment/.venv/bin/python" -B validate/compare_rerun.py >> "$LOG" 2>&1
echo "compare exit $? at $(date '+%Y-%m-%dT%H:%M:%S%z')" >> "$LOG"
