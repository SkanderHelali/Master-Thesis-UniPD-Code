#!/usr/bin/env bash
# run_neural_rate.sh: the MSA311's networks with the rate taken out.
#
# The plan file named in PLAN carries the reading rule and must be committed and unchanged: without that nothing is
# built or trained. The plan file itself is not part of this repository.
#
# Stage 0 (CPU): every stream is built and its forest checked against the stored rows (neural_rate.py
# --build-only): index, common_grid and interp_only on the evaluations of the scope. Stage 1 (GPU) runs only if every
# step of stage 0 ended with 0: it trains, one control and evaluation at a time, the unfiltered cells and then
# the defended cells that have power. A finished row is skipped on a rerun. A step that fails is recorded in
# status.tsv and the run goes on, and ends non-zero. A step's log is appended to, never overwritten.
#
# Usage:  systemd-run --user --collect -p MemoryMax=32G -p WorkingDirectory="$PWD" \
#             gnome-session-inhibit --inhibit suspend --reason "neural adversary, rate control" ./run_neural_rate.sh
#         STAGES=0 for the checks only; STAGES=1 for the trainings only (stage 0 must have passed in status.tsv).
# Output: neural/rate/<CONTROL>/<EVAL>/nn_MSA311.jsonl, neural/rate/log/<stage>_<CONTROL>_<EVAL>.log,
#         neural/rate/log/status.tsv
set -u
cd "$(dirname "$(readlink -f "$0")")" || exit 1

PY=${PY:-/usr/bin/python3}
MODEL=MSA311
EVALS="identity primary04"          # neural_rate.scope: the evaluations with a cell that reads more
PLAN=NEURAL_RATE_PLAN.md
LOG=${LOG:-neural/rate/log}
STAGES=${STAGES:-"0 1"}
MIN_FREE_GB=25                      # a long-window model: a few GB per stream and fold while a step runs

if ! git ls-files --error-unmatch "$PLAN" > /dev/null 2>&1 || ! git diff --quiet HEAD -- "$PLAN"; then
    echo "$PLAN is not committed, or differs from its commit: nothing is built or trained." >&2
    exit 1
fi
mkdir -p "$LOG"
fail=0

step() {                            # step STAGE CONTROL EVAL [arguments of neural_rate.py]
    local stage=$1 control=$2 eval=$3 t0=$SECONDS rc free
    shift 3
    free=$(df --output=avail -BG . | tail -n 1 | tr -dc '0-9')
    if [ "$free" -lt "$MIN_FREE_GB" ]; then
        echo "$(date -Is)	$stage	$control	$eval	disk	0" >> "$LOG/status.tsv"
        echo "stage $stage $control $eval: ${free} GB free, fewer than $MIN_FREE_GB. Not run." >&2
        fail=1
        return 1
    fi
    { echo "== $(date -Is) stage $stage $control $eval $*"; $PY neural_rate.py "$eval" "$MODEL" "$control" "$@"; } \
        >> "$LOG/stage${stage}_${control}_${eval}.log" 2>&1
    rc=$?
    echo "$(date -Is)	$stage	$control	$eval	$rc	$((SECONDS - t0))" >> "$LOG/status.tsv"
    [ "$rc" -eq 0 ] || fail=1
    return "$rc"
}

passed() {                          # the last stage-0 line of every control and evaluation says 0
    local control eval
    for control in index common_grid interp_only; do
        for eval in $EVALS; do
            [ "$(awk -F'\t' -v c="$control" -v e="$eval" '$2 == 0 && $3 == c && $4 == e {rc = $5} END {print rc}' \
                "$LOG/status.tsv" 2> /dev/null)" = "0" ] || return 1
        done
    done
}

case " $STAGES " in *" 0 "*)
    for control in index common_grid interp_only; do
        for eval in $EVALS; do
            step 0 "$control" "$eval" --build-only
        done
    done ;;
esac

case " $STAGES " in *" 1 "*)
    if ! passed; then
        echo "Stage 0 has not passed for every control and evaluation ($LOG/status.tsv): nothing is trained." >&2
        exit 1
    fi
    for control in common_grid interp_only; do
        for eval in $EVALS; do
            step 1 "$control" "$eval"
        done
    done ;;
esac

exit "$fail"
