#!/usr/bin/env bash
# The frozen-step run: the QT step is set from the training data only. Run from multi_sensor_dataset/, optionally
# under a memory limit:
#   systemd-run --user -p MemoryMax=24G -p Nice=10 --working-directory="<multi_sensor_dataset>" bash frozen/run_frozen.sh
# 1. Self-checks: the frozen runner with the POOLED σ must reproduce the pooled rows (incl. the none/calibseg tasks
#    split per fold) for each evaluation and each pipeline kind. Any failure stops the job.
# 2. Job 1: the fixed defences (hyb_k16; pressure hyb_0.35, hyb_0.25) with calibration from the training
#    data, every evaluation.
# 3. Job 2: every other σ-dependent config and calibration of the pooled runs (resumes past job 1's tasks).
# Chip-paced models and TMAG5273 run one at a time with 3 workers to bound memory. A model that fails is
# logged and the queue goes on; rerunning the script resumes.
set -uo pipefail
PY=${PY:-python3}
LOG=frozen/run.log
PRESSURE="BMP280 MS5607 LPS22HB"
HOST="VL53L0X VCNL4040 SGP40 AGS02MA VEML7700 TSL2591 APDS9960 MLX90393"
HEAVY="ENS160 LTR390 LIS3MDL ADXL343 MSA311 LIS3DH TMAG5273"
REVERSE_HOST="VL53L0X VCNL4040 SGP40 AGS02MA VEML7700 TSL2591 APDS9960 MLX90393"   # what swap/reverse ran
FAILED=0
say() { echo "=== $(date -u +%FT%TZ) $*" >> "$LOG"; }
run() { say "$*"; "$PY" frozen_eval.py "$@" >> "$LOG" 2>&1 || { FAILED=1; say "FAILED: $*"; }; }

check() { say "self-check $*"; "$PY" frozen_eval.py "$@" --self-check >> "$LOG" 2>&1 || { say "SELF-CHECK FAILED: $*"; exit 1; }; }
check within BMP280 --configs hyb_0.35 --calibs none,train --workers 8
check within SGP40 --configs hyb_k16 --workers 8
check within LTR390 --configs hyb_k16 --calibs none,train --workers 3
check identity MS5607 --configs hyb_0.35 --calibs none,train --workers 8
check identity SGP40 --configs hyb_k16 --workers 8
check primary BMP280 --configs hyb_0.35 --workers 3
check primary LTR390 --configs hyb_k16 --workers 3
check reverse VEML7700 --configs hyb_k16 --workers 3
say "self-checks passed"

queue() {   # EVAL [frozen_eval options]
  local ev=$1; shift
  local host=$HOST heavy=$HEAVY
  if [ "$ev" = reverse ]; then host=$REVERSE_HOST; heavy=""; fi
  run "$ev" $PRESSURE --workers 9 "$@"
  run "$ev" $host --workers 8 "$@"
  for m in $heavy; do run "$ev" "$m" --workers 3 "$@"; done
}
FIXED="--configs hyb_k16,hyb_0.35,hyb_0.25 --calibs train"
for ev in primary identity within reverse; do queue "$ev" $FIXED; done
say "job 1 (fixed defences, calib train) done, failed=$FAILED"
for ev in primary identity within reverse; do queue "$ev"; done
say "job 2 (every sigma-dependent cell) done, failed=$FAILED"
exit $FAILED
