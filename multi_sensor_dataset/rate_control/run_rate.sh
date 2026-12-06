#!/usr/bin/env bash
# The rate-only control on the chip-paced models. Run from multi_sensor_dataset/, optionally under a memory limit:
#   systemd-run --user -p MemoryMax=16G -p Nice=10 --working-directory="<multi_sensor_dataset>" bash rate_control/run_rate.sh EVAL...
# One model at a time, 3 workers (each task builds four streams of the whole evaluation, one chunk alive at a time).
# A model that fails is logged and the queue goes on; rerunning resumes. Every task reproduces its index row
# against frozen/ (clean: the pooled run) before the controls, or the model is refused (vote_observer.Mismatch).
set -uo pipefail
PY=${PY:-python3}
LOG=rate_control/run.log
MODELS="ENS160 LTR390 LIS3MDL ADXL343 MSA311 LIS3DH"
FAILED=0
say() { echo "=== $(date -u +%FT%TZ) $*" >> "$LOG"; }
run() { say "$*"; "$PY" rate_control.py "$@" >> "$LOG" 2>&1 || { FAILED=1; say "FAILED: $*"; }; }

for EV in "$@"; do
  for m in $MODELS; do run "$EV" "$m" --workers 3; done
done
say "done, failed=$FAILED"
