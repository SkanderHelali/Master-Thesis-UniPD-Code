#!/usr/bin/env bash
# The reverse direction (train s03, test s01 + s02) for the pressure pairs and the host-paced models only:
# the chip-paced phase of run_queue.sh is long, and the reverse is a consistency check, not the test.
# Run after swap/run_queue.sh.
set -euo pipefail
PY=${PY:-python3}
LOG=swap/run_reverse.log
run() { echo "=== $(date -u +%FT%TZ) $*" >> "$LOG"; "$PY" swap_eval.py --mode reverse "$@" >> "$LOG" 2>&1; }

run BMP280 MS5607 LPS22HB --workers 9
run VL53L0X VCNL4040 SGP40 AGS02MA VEML7700 TSL2591 APDS9960 MLX90393 --workers 6
echo "=== $(date -u +%FT%TZ) queue reverse done (pressure and host-paced only)" >> "$LOG"
