#!/usr/bin/env bash
# The signature profiles (signature_profile.py), run from multi_sensor_dataset/:
#   bash signature/run_signature.sh
# Both evaluations (identity, primary) per model group; the pressure pairs and the six models the thesis singles out
# first, then the rest. Pressure and host-paced models in one call each (8–9 workers), chip-paced models and TMAG5273
# one at a time with 3 workers (for memory). A model that fails is logged and the queue goes
# on; rerunning resumes (a task whose JSON exists is skipped). Every task reproduces its per-window rows before
# anything is read off the stream, or the model is refused (signature_profile.Mismatch).
set -uo pipefail
PY=${PY:-python3}
LOG=signature/run.log
EVALS="identity primary"
P_PRESSURE="BMP280 MS5607 LPS22HB"
P_HOST="VEML7700 AGS02MA"
P_HEAVY="LIS3DH LTR390 LIS3MDL"
R_HOST="VL53L0X VCNL4040 SGP40 TSL2591 APDS9960 MLX90393"
R_HEAVY="ENS160 ADXL343 MSA311 TMAG5273"
FAILED=0
say() { echo "=== $(date -u +%FT%TZ) $*" >> "$LOG"; }
run() { say "$*"; "$PY" signature_profile.py "$@" >> "$LOG" 2>&1 || { FAILED=1; say "FAILED: $*"; }; }

for EV in $EVALS; do
  run "$EV" $P_PRESSURE --workers 9
  run "$EV" $P_HOST --workers 8
  for m in $P_HEAVY; do run "$EV" "$m" --workers 3; done
done
say "priority models done, failed=$FAILED"
for EV in $EVALS; do
  run "$EV" $R_HOST --workers 8
  for m in $R_HEAVY; do run "$EV" "$m" --workers 3; done
done
say "done, failed=$FAILED"
exit $FAILED
