#!/usr/bin/env bash
# The vote observer. Run from multi_sensor_dataset/, optionally under a memory limit:
#   systemd-run --user -p MemoryMax=20G -p Nice=10 --working-directory="<multi_sensor_dataset>" bash vote/run_vote.sh EVAL...
# One evaluation at a time, pressure and host-paced models in one call each (8–9 workers), chip-paced models and
# TMAG5273 one at a time with 3 workers to bound memory. A model that fails is logged and the
# queue goes on; rerunning resumes (tasks already in the jsonl are skipped). Every task reproduces its per-window
# row before voting, or the model is refused (vote_observer.Mismatch).
set -uo pipefail
PY=${PY:-python3}
LOG=vote/run.log
PRESSURE="BMP280 MS5607 LPS22HB"
HOST="VL53L0X VCNL4040 SGP40 AGS02MA VEML7700 TSL2591 APDS9960 MLX90393"
HEAVY="ENS160 LTR390 LIS3MDL ADXL343 MSA311 LIS3DH TMAG5273"
FAILED=0
say() { echo "=== $(date -u +%FT%TZ) $*" >> "$LOG"; }
run() { say "$*"; "$PY" vote_observer.py "$@" >> "$LOG" 2>&1 || { FAILED=1; say "FAILED: $*"; }; }

for EV in "$@"; do
  run "$EV" $PRESSURE --workers 9
  run "$EV" $HOST --workers 8
  for m in $HEAVY; do run "$EV" "$m" --workers 3; done
done
say "done, failed=$FAILED"
