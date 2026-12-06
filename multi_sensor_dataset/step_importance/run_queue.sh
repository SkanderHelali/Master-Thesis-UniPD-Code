#!/bin/bash
# step_importance.py for the four step-sensitive models, in three tiers:
#   a  no filter and 16σ on every evaluation (the four cross folds, s03, s04);
#   b  the other steps of the sweep trained before the swap (primary, primary04): step_sweep/ has a row for each;
#   c  the other steps trained across the swap (cross, cross_b): no row on file, new accuracies.
# Two queues so the light models do not wait for the heavy ones (long windows, 3 workers):
#   bash step_importance/run_queue.sh light
#   bash step_importance/run_queue.sh heavy
# A model that fails is logged and the queue goes on; rerunning resumes (a finished task is skipped).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
case "${1:-}" in
  light) MODELS="VCNL4040 MLX90393" ;;
  heavy) MODELS="ADXL343 LIS3MDL" ;;
  *) echo "usage: $0 light|heavy" >&2; exit 2 ;;
esac
LOG=step_importance/run_$1.log
FAILED=0
say() { echo "=== $(date -u +%FT%TZ) $*" >> "$LOG"; }
tier() {   # NAME FLAG EVAL...
  local name=$1 flag=$2; shift 2
  for ev in "$@"; do
    for m in $MODELS; do
      say "tier $name $ev $m"
      "$PY" step_importance.py run "$ev" "$m" $flag >> "$LOG" 2>&1 || { FAILED=1; say "FAILED tier $name $ev $m"; }
    done
  done
  say "tier $name done, failed=$FAILED"
}
tier a "" cross cross_b primary primary04
tier b "--sweep" primary primary04
tier c "--sweep" cross cross_b
say "done, failed=$FAILED"
exit $FAILED
