#!/bin/bash
# step_sweep.py on the models the fixed defence holds on per window, with one worker: the short-window
# models only. The TMAG5273 (4,096-sample windows) is run separately.
#   systemd-run --user --collect --nice=19 -p MemoryMax=6G -p WorkingDirectory="$PWD" \
#       step_sweep/run_queue_holders.sh
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
MODELS=${MODELS:-"TSL2591 SGP40 VL53L0X ENS160"}
for ev in primary primary04; do
  for m in $MODELS; do
    echo "=== $(date -u +%FT%TZ) $ev $m"
    /usr/bin/python3 step_sweep.py run "$ev" "$m" --workers "${WORKERS:-1}" || echo "FAILED $ev $m"
  done
done
echo "=== $(date -u +%FT%TZ) done"
