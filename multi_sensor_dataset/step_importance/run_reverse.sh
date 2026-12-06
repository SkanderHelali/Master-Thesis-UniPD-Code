#!/bin/bash
# The heavy models' step sweeps from the far end: a second queue takes run_queue.sh heavy's tiers c and b in
# reverse order, so the two meet in the middle. A finished task
# is skipped by whichever queue reaches it second; one computed twice where they meet is written twice with the
# same content.
#   systemd-run --user -p MemoryMax=22G -p Nice=10 --working-directory="<multi_sensor_dataset>" bash step_importance/run_reverse.sh
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
LOG=step_importance/run_reverse.log
FAILED=0
say() { echo "=== $(date -u +%FT%TZ) $*" >> "$LOG"; }
for ev in cross_b cross primary04 primary; do
  for m in LIS3MDL ADXL343; do
    say "reverse $ev $m"
    "$PY" step_importance.py run "$ev" "$m" --sweep >> "$LOG" 2>&1 || { FAILED=1; say "FAILED reverse $ev $m"; }
  done
done
say "done, failed=$FAILED"
exit $FAILED
