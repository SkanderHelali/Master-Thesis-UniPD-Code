#!/usr/bin/env bash
# Training across the swap: swap_eval's `cross` (s01+s03 ↔ s02+s04) and `cross_b` (s01+s04 ↔ s02+s03)
# modes, where every fold holds one session from each side of the swap, so the classifier sees each unit in both
# slots. Pooled run first (swap_eval: clean + hyb_k16, every calibration), then its frozen twin (frozen_eval:
# hyb_k16 with calibrations none and train). Light sensors first, then the other swapped models; pressure was not
# swapped, so it has no cross mode. Usage:
#   systemd-run --user -p MemoryMax=24G -p Nice=10 --working-directory="<multi_sensor_dataset>" bash frozen/run_cross.sh
# A model that fails is logged and the queue goes on; rerunning the script resumes.
set -uo pipefail
PY=${PY:-python3}
LOG=frozen/run_cross.log
LIGHT_HOST="VEML7700 TSL2591 APDS9960 VCNL4040"
LIGHT_HEAVY="LTR390"
REST_HOST="VL53L0X SGP40 AGS02MA MLX90393"
REST_HEAVY="ENS160 LIS3MDL ADXL343 MSA311 LIS3DH TMAG5273"
FAILED=0
say() { echo "=== $(date -u +%FT%TZ) $*" >> "$LOG"; }
both() {   # MODE WORKERS MODEL...
  local mode=$1 w=$2; shift 2
  say "pooled $mode $*"
  "$PY" swap_eval.py "$@" --mode "$mode" --workers "$w" >> "$LOG" 2>&1 || { FAILED=1; say "FAILED pooled $mode $*"; return; }
  say "frozen $mode $*"
  "$PY" frozen_eval.py "$mode" "$@" --configs hyb_k16 --calibs none,train --workers "$w" >> "$LOG" 2>&1 \
    || { FAILED=1; say "FAILED frozen $mode $*"; }
}
phase() {  # HOST HEAVY
  for mode in cross cross_b; do
    both "$mode" 8 $1
    for m in $2; do both "$mode" 3 "$m"; done
  done
}
phase "$LIGHT_HOST" "$LIGHT_HEAVY"
say "light done, failed=$FAILED"
phase "$REST_HOST" "$REST_HEAVY"
say "done, failed=$FAILED"
exit $FAILED
