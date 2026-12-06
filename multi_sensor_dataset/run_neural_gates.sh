#!/usr/bin/env bash
# run_neural_gates.sh — the power gates: the networks on the unfiltered streams of twelve models.
# No defended stream is built or trained here.
#
# Stage A builds every unfiltered stream, checks it against the forest's reference rows and keeps its window cache, so a
# model the identity check refuses is known before a network is trained. Stage B trains, one model and evaluation
# at a time on the one GPU, and drops each cache when its trainings are done. A finished row is skipped on a
# rerun; a step that fails is recorded in status.tsv and the run goes on.
#
# Usage:  systemd-run --user --collect -p MemoryMax=32G -p WorkingDirectory="$PWD" \
#             gnome-session-inhibit --inhibit suspend --reason "neural adversary gates" ./run_neural_gates.sh
#         A third gate table: SHORT="APDS9960 VCNL4040" LONG="MLX90393 LIS3MDL" LOG=neural/gates3 (with -E for each)
#         A further model (LIS3DH; its existing identity rows are skipped as done):
#             SHORT= LONG=LIS3DH LOG=neural/gates2 ./run_neural_gates.sh    (same systemd-run line, with -E for each)
# Output: neural/<EVAL>/nn_<MODEL>.jsonl (rows), neural/gates/<stage>_<EVAL>_<MODEL>.log, neural/gates/status.tsv
set -u
cd "$(dirname "$(readlink -f "$0")")" || exit 1

PY=${PY:-/usr/bin/python3}
LOG=${LOG:-neural/gates}
SHORT=${SHORT-"BMP280 LPS22HB MS5607 TSL2591 SGP40 VL53L0X ENS160 VEML7700 LTR390 AGS02MA"}   # 256-sample windows
LONG=${LONG-"TMAG5273 MSA311"}                                                               # 4,096 and 6,313 samples
EVALS="identity primary primary04"
MIN_FREE_GB=25          # stage A keeps its caches (a long-window model: a few GB per fold); below this it stops keeping

mkdir -p "$LOG"
STATUS="$LOG/status.tsv"

free_gb() { df --output=avail -BG . | LC_ALL=C tail -n 1 | tr -dc '0-9'; }

step() {                # step STAGE EVAL MODEL [neural_adversary.py options]
    local stage=$1 eval_=$2 model=$3 t0=$SECONDS rc
    shift 3
    $PY neural_adversary.py "$eval_" "$model" --streams clean "$@" > "$LOG/${stage}_${eval_}_${model}.log" 2>&1
    rc=$?
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(date -Is)" "$stage" "$eval_" "$model" "$rc" "$((SECONDS - t0))" >> "$STATUS"
}

for model in $SHORT $LONG; do
    for eval_ in $EVALS; do
        free=$(free_gb)
        if [ "${free:-0}" -lt "$MIN_FREE_GB" ]; then        # stage B then builds this one itself, and drops it
            printf '%s\tbuild\t%s\t%s\tskipped: disk\t0\n' "$(date -Is)" "$eval_" "$model" >> "$STATUS"
            continue
        fi
        step build "$eval_" "$model" --build-only
    done
done

for model in $SHORT $LONG; do
    for eval_ in $EVALS; do
        step train "$eval_" "$model"
    done
done
printf '%s\tdone\t-\t-\t0\t%s\n' "$(date -Is)" "$SECONDS" >> "$STATUS"
