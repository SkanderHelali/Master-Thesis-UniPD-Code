#!/bin/bash
# step_sweep.py over the three evaluations, fast models first
cd "$(dirname "$0")/.."
for ev in primary04 primary postx; do
  for m in VCNL4040 MLX90393 ADXL343 LIS3MDL; do
    echo "=== $(date -u +%FT%TZ) $ev $m"
    python step_sweep.py run "$ev" "$m" || echo "FAILED $ev $m"
  done
done
echo "=== $(date -u +%FT%TZ) done"
