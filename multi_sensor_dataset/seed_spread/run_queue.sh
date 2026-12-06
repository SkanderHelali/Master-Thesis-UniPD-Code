#!/usr/bin/env bash
# The seed spread: the control on a pressure pair first (it must reproduce the
# stored rows, or nothing runs), then every model on primary and on primary04, four extra seeds each, one
# worker. Light models first; the long-window ones last. Resumable:
# run_eval and vote_observer skip the tasks already in their files.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=/usr/bin/python3
LIGHT="BMP280 LPS22HB MS5607 TSL2591 VEML7700 SGP40 AGS02MA VL53L0X APDS9960 VCNL4040 MLX90393"
HEAVY="ENS160 LTR390 MSA311 ADXL343 LIS3MDL LIS3DH TMAG5273"
echo "=== $(date -u +%FT%TZ) control primary BMP280"
$PY seed_spread.py control primary BMP280 --workers 1
for ev in primary primary04; do
  for m in $LIGHT $HEAVY; do
    echo "=== $(date -u +%FT%TZ) run $ev $m"
    $PY seed_spread.py run "$ev" "$m" --seeds 1,2,3,4 --workers 1
  done
done
$PY seed_spread.py summarize --seeds 1,2,3,4
echo "=== $(date -u +%FT%TZ) done"
