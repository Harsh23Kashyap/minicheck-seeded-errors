#!/bin/bash
# Clean rerun of the AMENDMENT-5 analysis in a fresh venv into results/rerun-7/; compare, then validate the rerun outputs.
set -u
PKG=.
TK=../../toolkit
LOG=$PKG/results/logs/rerun-7-launch.log
EMPTY=$PKG/private/rerun-7-empty-cache
VENV=$PKG/environment/.venv-rerun-7
OUT=results/rerun-7/test-amendment-5-analysis
R_ANA=$PKG/results/rerun-7-analyse-receipt.json.gz
echo "launch $(date '+%Y-%m-%dT%H:%M:%S%z') pid $$" >> "$LOG"
if ! grep -q "^analyse exit 0" "$PKG/results/logs/amendment-5-launch.log"; then
  echo "refusing: the AMENDMENT-5 run has not ended with analyse exit 0" >> "$LOG"; exit 2
fi
for p in "$EMPTY" "$VENV" "$PKG/results/rerun-7" "$R_ANA" "$PKG/results/rerun-amendment-5.json" "$PKG/results/rerun-amendment-5-validation.json"; do
  if [ -e "$p" ]; then echo "refusing: $p exists" >> "$LOG"; exit 2; fi
done
mkdir -p "$EMPTY"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 UV_NO_CACHE=1 UV_HTTP_RETRIES=10
export HF_HOME=$EMPTY/hf TORCH_HOME=$EMPTY/torch XDG_CACHE_HOME=$EMPTY/xdg
cd "$TK" && PRT_HEAVY_GB=2 UV_PROJECT_ENVIRONMENT=$VENV python3 -m prt heavy -- \
  uv sync --frozen --no-cache -p 3.12 --project "$PKG/environment" >> "$LOG" 2>&1
erc=$?
echo "env build exit $erc at $(date '+%Y-%m-%dT%H:%M:%S%z')" >> "$LOG"
if [ "$erc" -ne 0 ]; then exit "$erc"; fi
"$VENV/bin/python" -B -c "import sys, numpy; print('env', sys.version.split()[0], 'numpy', numpy.__version__, sys.executable)" >> "$LOG" 2>&1
cd "$PKG" && "$VENV/bin/python" -B "$PKG/scripts/receipt.py" "$R_ANA" -- \
  "$VENV/bin/python" -B "$PKG/scripts/analyse_amendment4.py" --in results/test-amendment-5 --out "$OUT" >> "$LOG" 2>&1
rc=$?
echo "analyse exit $rc at $(date '+%Y-%m-%dT%H:%M:%S%z')" >> "$LOG"
if [ "$rc" -ne 0 ]; then echo "compare skipped: analyse did not finish" >> "$LOG"; exit "$rc"; fi
cd "$PKG" && "$PKG/environment/.venv/bin/python" -B validate/compare_rerun_amendment5.py --rerun "$OUT" \
  --receipt results/rerun-7-analyse-receipt.json.gz --venv "$VENV" --launcher scripts/rerun_launch_7.sh \
  --launch-log results/logs/rerun-7-launch.log >> "$LOG" 2>&1
echo "compare exit $? at $(date '+%Y-%m-%dT%H:%M:%S%z')" >> "$LOG"
cd "$PKG" && "$VENV/bin/python" -B validate/validate_amendment5.py --a4 "$OUT" \
  --out results/rerun-amendment-5-validation.json >> "$LOG" 2>&1
echo "rerun validation exit $? at $(date '+%Y-%m-%dT%H:%M:%S%z')" >> "$LOG"
