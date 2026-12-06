#!/usr/bin/env bash
# Splits the seed spread's primary04 half over two jobs once the other queues are done.
# Waits until the main queue has finished primary (its log reaches "run primary04"), stops it there (run_eval and
# vote_observer resume from the rows already written), waits for the other queue (das-queue) to end, then runs the light and the
# heavy models of primary04 as two units with disjoint model lists, and summarizes when both are done.
set -euo pipefail
cd "$(dirname "$0")/.."
LOG=seed_spread/run.log
until grep -q "run primary04" "$LOG"; do sleep 60; done
systemctl --user stop seed-spread
echo "=== $(date -u +%FT%TZ) main queue stopped at the start of primary04"
while systemctl --user is-active -q das-queue; do sleep 120; done
LIGHT="BMP280 LPS22HB MS5607 TSL2591 VEML7700 SGP40 AGS02MA VL53L0X APDS9960 VCNL4040 MLX90393"
HEAVY="ENS160 LTR390 MSA311 ADXL343 LIS3MDL LIS3DH TMAG5273"
for part in light heavy; do
  models=$([ "$part" = light ] && echo "$LIGHT" || echo "$HEAVY")
  systemd-run --user --collect --unit "seed-spread-$part" --nice=19 -p MemoryMax=12G --working-directory="$PWD" \
    bash -c "for m in $models; do echo \"=== \$(date -u +%FT%TZ) run primary04 \$m\"; /usr/bin/python3 seed_spread.py run primary04 \$m --seeds 1,2,3,4 --workers 1; done > seed_spread/run_$part.log 2>&1"
done
echo "=== $(date -u +%FT%TZ) started seed-spread-light and seed-spread-heavy"
while systemctl --user is-active -q seed-spread-light || systemctl --user is-active -q seed-spread-heavy; do sleep 120; done
/usr/bin/python3 seed_spread.py summarize --seeds 1,2,3,4
echo "=== $(date -u +%FT%TZ) done"
