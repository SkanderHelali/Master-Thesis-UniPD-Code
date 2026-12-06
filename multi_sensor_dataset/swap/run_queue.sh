#!/usr/bin/env bash
# The swap evaluation's run order, run from multi_sensor_dataset/:
#   bash swap/run_queue.sh MODE
# MODE = primary (train s01 + s02, test s03) or reverse (train s03, test s01 + s02).
# Pressure and the light host-paced models first (small), then the chip-paced ones one at a time with 3 workers
# (a 14-worker run was OOM-killed on TMAG5273; LIS3DH peaked at ~12 GB on two sessions), TMAG5273 last at 3.
# The chip-paced phase waits for the time-stamp run (swap-rate) to finish so the two never load data together.
set -euo pipefail
MODE=${1:-primary}
PY=${PY:-python3}
LOG=swap/run_${MODE}.log
run() { echo "=== $(date -u +%FT%TZ) $*" >> "$LOG"; "$PY" swap_eval.py --mode "$MODE" "$@" >> "$LOG" 2>&1; }

run BMP280 MS5607 LPS22HB --workers 9
run VL53L0X VCNL4040 SGP40 AGS02MA VEML7700 TSL2591 APDS9960 MLX90393 --workers 6
while systemctl --user is-active --quiet swap-rate; do sleep 60; done
for m in ENS160 LTR390 LIS3MDL ADXL343 MSA311 LIS3DH TMAG5273; do
  run "$m" --workers 3
done
echo "=== $(date -u +%FT%TZ) queue $MODE done" >> "$LOG"
