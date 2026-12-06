#!/bin/bash
# step_importance_shape.py for the four step-sensitive models: the shape forest of every profile
# step_importance.py has on file, on the four evaluations. Two queues, run from multi_sensor_dataset/, optionally
# under a memory limit:
#   systemd-run --user -p MemoryMax=10G -p Nice=10 --working-directory="<multi_sensor_dataset>" bash step_importance/run_shape_queue.sh light
#   systemd-run --user -p MemoryMax=22G -p Nice=10 --working-directory="<multi_sensor_dataset>" bash step_importance/run_shape_queue.sh heavy
# WORKERS=<n> overrides the model's worker count (when something else is using the memory).
# A model that fails is logged and the queue goes on; rerunning resumes (a finished task is skipped). The log is
# appended to.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/usr/bin/python3}
case "${1:-}" in
  light) MODELS="VCNL4040 MLX90393" ;;
  heavy) MODELS="ADXL343 LIS3MDL" ;;
  *) echo "usage: $0 light|heavy" >&2; exit 2 ;;
esac
LOG=step_importance/run_shape_$1.log
FAILED=0
say() { echo "=== $(date -u +%FT%TZ) $*" >> "$LOG"; }
for ev in primary primary04 cross cross_b; do
  for m in $MODELS; do
    say "$ev $m"
    # shellcheck disable=SC2086
    "$PY" step_importance_shape.py run "$ev" "$m" ${WORKERS:+--workers $WORKERS} >> "$LOG" 2>&1 || { FAILED=1; say "FAILED $ev $m"; }
  done
done
say "done, failed=$FAILED"
exit $FAILED
