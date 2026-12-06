#!/usr/bin/env bash
# run_neural_defended.sh: the networks on the defended streams, on the cells the gate table lets through.
#
# The gate table of the phase (neural_gates.py) must be in history, as committed, and be to the byte what the
# unfiltered rows give (neural_gates.py --check): without that nothing is built or trained. A model and evaluation
# with no `gated` line is not touched; within one, neural_adversary.py trains the
# gated cells only (--gates) and skips a fold that has none.
#
# Stage A builds every defended stream with a gated cell, checks it against the forest's reference rows and keeps
# its window cache, so a model the identity check refuses is known before a network is trained. Stage B trains,
# one model and evaluation at a time on the one GPU, and drops each cache when its trainings are done. A finished
# row is skipped on a rerun; a step that fails is recorded in status.tsv and the run goes on, and ends non-zero.
# The table is checked again before every step: a table edited or replaced during the run stops the steps after it.
#
# Usage:  ./run_neural_defended.sh
#         PHASE=2 for the table of phase 2 (LIS3DH).
#         PHASE=3 LONG="MLX90393 LIS3MDL" LOG=neural/defended3 for the third table: the two
#         short-window models first.
# Output: neural/<EVAL>/nn_<MODEL>.jsonl (rows), neural/defended/<stage>_<EVAL>_<MODEL>.log, neural/defended/status.tsv
set -u
cd "$(dirname "$(readlink -f "$0")")" || exit 1

PY=${PY:-/usr/bin/python3}
PHASE=${PHASE:-1}
TABLE="neural/gate_table_phase$PHASE.tsv"
LOG=${LOG:-neural/defended}
LONG=${LONG-"TMAG5273 MSA311 LIS3DH"}   # long windows: trained last (phase 3: LONG="MLX90393 LIS3MDL")
MIN_FREE_GB=25          # stage A keeps its caches (a long-window model: a few GB per fold); below this it stops keeping

committed() {           # in history, as committed, and (once SUM is taken) the file this run started with
    git ls-files --error-unmatch "$TABLE" > /dev/null 2>&1 && git diff --quiet HEAD -- "$TABLE" &&
        [ "$(sha256sum < "$TABLE")" = "${SUM:-$(sha256sum < "$TABLE")}" ]
}

if ! committed; then
    echo "$TABLE is not committed, or differs from its commit: no defended cell is trained." >&2
    exit 1
fi
SUM=$(sha256sum < "$TABLE")
if ! $PY neural_gates.py --phase "$PHASE" --check ||            # whole, and what the unfiltered rows give today
        [ "$(head -n 1 "$TABLE" | cut -f 1,2,6)" != "$(printf 'eval\tmodel\tstatus')" ]; then
    echo "$TABLE: not the table neural_gates.py writes from the result rows: no defended cell is trained." >&2
    exit 1
fi

mkdir -p "$LOG"
STATUS="$LOG/status.tsv"

# EVAL:MODEL with a gated cell, in the table's order, the long-window models last
PAIRS=$(awk -F'\t' -v long=" $LONG " 'NR > 1 && $6 == "gated" && !seen[$1 ":" $2]++ {
            if (index(long, " " $2 " ")) late = late $1 ":" $2 "\n"; else printf "%s:%s\n", $1, $2 }
        END { printf "%s", late }' "$TABLE")

FAILED=0

free_gb() { df --output=avail -BG . | LC_ALL=C tail -n 1 | tr -dc '0-9'; }

step() {                # step STAGE EVAL MODEL [neural_adversary.py options]
    local stage=$1 eval_=$2 model=$3 t0=$SECONDS rc
    shift 3
    if committed; then
        $PY neural_adversary.py "$eval_" "$model" --streams defended --gates "$TABLE" "$@" \
            > "$LOG/${stage}_${eval_}_${model}.log" 2>&1
        rc=$?
    else
        rc="refused: the table changed"
    fi
    [ "$rc" = 0 ] || FAILED=$((FAILED + 1))
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(date -Is)" "$stage" "$eval_" "$model" "$rc" "$((SECONDS - t0))" >> "$STATUS"
}

for pair in $PAIRS; do
    free=$(free_gb)
    if [ "${free:-0}" -lt "$MIN_FREE_GB" ]; then            # stage B then builds this one itself, and drops it
        printf '%s\tbuild\t%s\t%s\tskipped: disk\t0\n' "$(date -Is)" "${pair%%:*}" "${pair#*:}" >> "$STATUS"
        continue
    fi
    step build "${pair%%:*}" "${pair#*:}" --build-only
done

for pair in $PAIRS; do
    step train "${pair%%:*}" "${pair#*:}"
done

printf '%s\tdone\t-\t-\t%s\t%s\n' "$(date -Is)" "$FAILED" "$SECONDS" >> "$STATUS"    # the count of failed steps
[ "$FAILED" = 0 ]
