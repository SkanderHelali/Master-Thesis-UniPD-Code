#!/usr/bin/env bash
# s04_swapped in the swap evaluation. Run from multi_sensor_dataset/, optionally under a memory limit:
#   systemd-run --user -p MemoryMax=24G -p Nice=10 --working-directory="<multi_sensor_dataset>" \
#     systemd-inhibit --what=idle:sleep --who=thesis-s04 --why="s04 swap evaluation" bash swap/run_queue_s04.sh
# 1. Gates: the identity mode must reproduce the stored xsess rows (the cross_session `exclude` setting is inert
#    for windows without one), and the frozen runner with the pooled σ the swap/primary rows. Either failing stops
#    the job.
# 2. swap_eval, modes primary04 (s01 + s02 → s04 without the hot hours), primary04_all (every hour), postx
#    (s03 ↔ s04): clean and the fixed defences, as swap/run_queue.sh ran primary.
# 3. swap_rate --s04 clean / all (the time-stamp adversary), after the chip-paced phase so the two never load
#    data together.
# 4. frozen_eval on the three modes: the σ-dependent configs with their step from the training data.
# Chip-paced models one at a time with 3 workers, TMAG5273 with 2 on primary04_all (it loads the most). A model
# that fails is logged and the queue goes on; rerunning the script resumes.
set -uo pipefail
PY=${PY:-python3}
LOG=swap/run_s04.log
PRESSURE="BMP280 MS5607 LPS22HB"
HOST="VL53L0X VCNL4040 SGP40 AGS02MA VEML7700 TSL2591 APDS9960 MLX90393"
HEAVY="ENS160 LTR390 LIS3MDL ADXL343 MSA311 LIS3DH TMAG5273"
MODES="primary04 primary04_all postx"
FAILED=0
say() { echo "=== $(date -u +%FT%TZ) $*" >> "$LOG"; }
run() { say "$*"; "$PY" "$@" >> "$LOG" 2>&1 || { FAILED=1; say "FAILED: $*"; }; }
gate() { say "gate: $*"; "$PY" "$@" >> "$LOG" 2>&1 || { say "GATE FAILED: $*"; exit 1; }; }
gate swap_eval.py --self-check BMP280 --workers 8
gate swap_eval.py --self-check LTR390 --workers 3
gate frozen_eval.py primary BMP280 --self-check --configs hyb_0.35 --workers 8
say "gates passed"
for mode in $MODES; do
  run swap_eval.py --mode "$mode" $PRESSURE --workers 9
  run swap_eval.py --mode "$mode" $HOST --workers 6
  for m in $HEAVY; do
    w=3; [ "$mode" = primary04_all ] && [ "$m" = TMAG5273 ] && w=2
    run swap_eval.py --mode "$mode" "$m" --workers "$w"
  done
done
say "swap_eval done, failed=$FAILED"
run swap_rate.py --s04 clean
run swap_rate.py --s04 all
say "swap_rate done, failed=$FAILED"
for ev in $MODES; do
  run frozen_eval.py "$ev" $PRESSURE --workers 9
  run frozen_eval.py "$ev" $HOST --workers 8
  for m in $HEAVY; do run frozen_eval.py "$ev" "$m" --workers 3; done
done
say "frozen_eval done, failed=$FAILED"
say "queue done, failed=$FAILED"
exit $FAILED
