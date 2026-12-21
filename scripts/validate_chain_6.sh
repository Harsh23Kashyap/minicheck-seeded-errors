#!/bin/bash
# Waits for the AMENDMENT-4 run to end, then runs the second implementation and the clean rerun of its analysis.
set -u
PKG=.
FIRST_LOG=$PKG/results/logs/amendment-4-launch.log
LOG=$PKG/results/logs/amendment-4-validate-chain.log
echo "chain start $(date '+%Y-%m-%dT%H:%M:%S%z') pid $$" >> "$LOG"
for _ in $(seq 1 480); do
  if grep -q "^analyse exit" "$FIRST_LOG" || grep -Eq "^score exit [1-9]" "$FIRST_LOG"; then break; fi
  sleep 60
done
if ! grep -q "^analyse exit 0" "$FIRST_LOG"; then
  echo "stopped: first run did not end with analyse exit 0 ($(tail -1 "$FIRST_LOG"))" >> "$LOG"; exit 3
fi
echo "first run ended $(date '+%Y-%m-%dT%H:%M:%S%z')" >> "$LOG"
cd "$PKG" && environment/.venv/bin/python -B validate/validate_amendment4.py >> "$LOG" 2>&1
echo "validation exit $? at $(date '+%Y-%m-%dT%H:%M:%S%z')" >> "$LOG"
bash "$PKG/scripts/rerun_launch_6.sh"
echo "rerun launcher exit $? at $(date '+%Y-%m-%dT%H:%M:%S%z')" >> "$LOG"
