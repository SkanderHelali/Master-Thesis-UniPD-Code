#!/usr/bin/env bash
# The gain term on the models whose defended cross-swap leak is the chip's or untested:
# AGS02MA, LIS3DH, APDS9960, VCNL4040.
# Every evaluation gain_calib.py knows; host-paced models first with 8 workers, LIS3DH (chip-paced) last with 3.
#   systemd-run --user -p MemoryMax=18G -p Nice=10 --working-directory="<multi_sensor_dataset>" bash gain_calib/run_gain_rest.sh
# A model that fails is logged and the queue goes on; rerunning the script resumes (done tasks are skipped).
set -uo pipefail
PY=${PY:-python3}
LOG=gain_calib/run_gain_rest.log
FAILED=0
say() { echo "=== $(date -u +%FT%TZ) $*" >> "$LOG"; }
one() {   # WORKERS MODEL
  for ev in identity primary primary04 cross cross_b; do
    say "gain $ev $2"
    "$PY" gain_calib.py run "$ev" "$2" --workers "$1" >> "$LOG" 2>&1 || { FAILED=1; say "FAILED $ev $2"; }
  done
}
for m in AGS02MA APDS9960 VCNL4040; do one 8 "$m"; done
one 3 LIS3DH
say "done, failed=$FAILED"
exit $FAILED
