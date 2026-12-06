#!/bin/bash
# step_centred.py on the two evaluations tested in the layout of their training: identity (s01 ↔ s02)
# and postx (s03 ↔ s04), both variants at every config. The reason and the criterion are in step_centred.py's
# docstring.
#   systemd-run --user --collect -p MemoryMax=6G -p Nice=10 -E WORKERS=2 --working-directory="<multi_sensor_dataset>" bash step_centred/run_same.sh VCNL4040 MLX90393
# A model that fails is logged and the queue goes on; rerunning resumes. The log is appended to.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/usr/bin/python3}
[ $# -gt 0 ] || { echo "usage: $0 MODEL [MODEL ...]" >&2; exit 2; }
LOG=step_centred/run_same.log
FAILED=0
say() { echo "=== $(date -u +%FT%TZ) $*" >> "$LOG"; }
for ev in identity postx; do
  for m in "$@"; do
    say "$ev $m"
    # shellcheck disable=SC2086
    PYTHONDONTWRITEBYTECODE=1 "$PY" step_centred.py run "$ev" "$m" ${WORKERS:+--workers $WORKERS} >> "$LOG" 2>&1 || { FAILED=1; say "FAILED $ev $m"; }
  done
done
say "done, failed=$FAILED"
exit $FAILED
