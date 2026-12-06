#!/bin/bash
# step_centred.py for the four step-sensitive models: bins centred on the calibrated level, and the
# LIS3MDL without its norm rail, on the four evaluations. Two queues, as step_importance/run_shape_queue.sh:
#   systemd-run --user --collect -p MemoryMax=10G -p Nice=10 --working-directory="<multi_sensor_dataset>" bash step_centred/run_queue.sh light
#   systemd-run --user --collect -p MemoryMax=22G -p Nice=10 --working-directory="<multi_sensor_dataset>" bash step_centred/run_queue.sh heavy
# WORKERS=<n> overrides the model's worker count (when something else is using the memory).
# A model that fails is logged and the queue goes on; rerunning resumes (a finished task is skipped), so the heavy
# queue can be stopped for a GPU run and started again. The log is appended to.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/usr/bin/python3}
case "${1:-}" in
  light) MODELS="VCNL4040 MLX90393" ;;
  heavy) MODELS="ADXL343 LIS3MDL" ;;
  *) echo "usage: $0 light|heavy" >&2; exit 2 ;;
esac
LOG=step_centred/run_$1.log
FAILED=0
say() { echo "=== $(date -u +%FT%TZ) $*" >> "$LOG"; }
for ev in primary primary04 cross cross_b; do
  for m in $MODELS; do
    say "$ev $m"
    # shellcheck disable=SC2086
    PYTHONDONTWRITEBYTECODE=1 "$PY" step_centred.py run "$ev" "$m" ${WORKERS:+--workers $WORKERS} >> "$LOG" 2>&1 || { FAILED=1; say "FAILED $ev $m"; }
  done
done
say "done, failed=$FAILED"
exit $FAILED
