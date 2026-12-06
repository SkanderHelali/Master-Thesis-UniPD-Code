#!/usr/bin/env bash
# The Das et al. obfuscation. Waits for the seed-spread unit to end (set NOWAIT to skip),
# runs the identity controls (nothing runs if one fails), then the pressure dataset and
# the two post-swap evaluations, light models first.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=/usr/bin/python3
[ -n "${NOWAIT:-}" ] || while systemctl --user is-active -q seed-spread; do sleep 120; done
LIGHT="BMP280 LPS22HB MS5607 TSL2591 VEML7700 SGP40 AGS02MA VL53L0X APDS9960 VCNL4040 MLX90393"
HEAVY="ENS160 LTR390 MSA311 ADXL343 LIS3MDL LIS3DH TMAG5273"
for s in LPS22HB MS5607; do
  echo "=== $(date -u +%FT%TZ) control-pressure $s"; $PY das_obfuscation.py control-pressure "$s"
done
for m in BMP280 TSL2591; do
  echo "=== $(date -u +%FT%TZ) control-multi primary $m"; $PY das_obfuscation.py control-multi primary "$m"
done
for s in LPS22HB MS5607 BMP280; do
  echo "=== $(date -u +%FT%TZ) pressure $s"; $PY das_obfuscation.py pressure "$s"
done
for ev in primary primary04; do
  for m in $LIGHT $HEAVY; do
    echo "=== $(date -u +%FT%TZ) multi $ev $m"; $PY das_obfuscation.py multi "$ev" "$m"
  done
done
$PY das_obfuscation.py summarize
echo "=== $(date -u +%FT%TZ) done"
