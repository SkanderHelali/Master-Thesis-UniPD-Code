#!/usr/bin/env python3
"""
vote_gain.py — the vote observer on the gain-calibrated streams

The "≤ 56 % at M = 16" for the gain term is the averaging observer's number. vote_observer.py runs with the
offset calibration only, so whether the gain term holds against the vote is not settled by it. This runs the
same vote, unchanged, on the stream gain_calib.py builds with the gain fit:

* `frozen_eval.setup` is followed by what `gain_calib.run` does: `prelim_generic.constants` is replaced by
  `gain_calib.constants` with the gain fit switched on (offset on the channel's lattice, gain as fitted);
* the only config is the fixed defence (`hyb_k16`, step frozen on the fold's training data, calibration `train`);
* the reference rows are the `gain` rows of gain_calib/<eval>/gain_<MODEL>.jsonl. vote_observer recomputes the
  per-window row and refuses the model unless it equals that row (`acc`, `n_test`, `n_correct`), so a vote is only
  written for the stream the gain numbers were computed on. gain_calib ran its persistent observer
  at M = 16 only: the vote's groups at M = 16 are checked against that row's group count, those at M = 64 and
  128 have no persist row to be checked against (`persist_acc` is then null).

Everything else is vote_observer's: the forest, the groups and their RNG, the two votes, the row schema.

Usage:  python vote_gain.py EVAL [MODEL ...] [--workers N]        EVAL ∈ identity, primary, primary04
Output: vote_gain/<EVAL>/prelim_<MODEL>.jsonl (+ _meta.json), the rows of vote/ with the gain calibration
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gain_calib as G                       # noqa: E402
import vote_observer as V                    # noqa: E402

F, PG, PP, S = V.F, V.PG, V.PP, V.S
MODELS = ['VEML7700', 'LTR390', 'AGS02MA']   # signature_profile.GAIN_MODELS: where the gain term applies
EVALS = V.EVALS
NAME = G.NAME
OUT = os.path.join(HERE, 'vote_gain')
WORKERS = 1                                  # one worker
_setup = F.setup                             # frozen_eval's own


def reference_rows(eval_, model, config, featset=V.FEATSET, root=None):
    """{(config, fold, attack, M): row} of the gain rows of gain_calib/<eval>/gain_<MODEL>.jsonl (per_window and
    persist, one feature set), in vote_observer.reference_rows' shape."""
    out = {}
    for l in open(os.path.join(root or G.OUT, eval_, f'gain_{model}.jsonl')):
        r = json.loads(l)
        if r.get('calib_kind') == 'gain' and r['config'] == config and r['featset'] == featset \
                and r['attack'] in ('per_window', 'persist'):
            out[(config, r['fold'], r['attack'], int(r['M']))] = r
    return out


def setup(eval_, model):
    """frozen_eval.setup, then the gain fit in place of the offset one, as gain_calib.run sets it."""
    st = _setup(eval_, model)
    G.GAIN = True
    PG.constants = G.constants
    return st


def run(eval_, model, workers=None, out_root=OUT):
    """vote_observer.run on the gain stream; the three hooks are put back whatever happens."""
    saved = (F.setup, V.reference_rows, V.configs_of, PG.constants, G.GAIN)
    F.setup, V.reference_rows, V.configs_of = setup, reference_rows, lambda m: [NAME]
    try:
        return V.run(eval_, model, workers or WORKERS, out_root)
    finally:
        F.setup, V.reference_rows, V.configs_of, PG.constants, G.GAIN = saved


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('eval', choices=EVALS)
    ap.add_argument('models', nargs='*')
    ap.add_argument('--workers', type=int)
    a = ap.parse_args(argv)
    PG.R.load_published('LPS22HB')
    PP.P = PG.P = PG.R.P
    S.check_swap_record()
    for m in a.models or MODELS:
        run(a.eval, m, a.workers)
    return 0


if __name__ == '__main__':  # pragma: no cover
    sys.exit(main())
