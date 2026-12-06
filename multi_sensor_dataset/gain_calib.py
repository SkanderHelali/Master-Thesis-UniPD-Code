#!/usr/bin/env python3
"""
gain_calib.py: the defence with an offset + gain calibration in place of the offset one

VEML7700's and LTR390's defended leak is the chip's level, and their unit-2 / unit-1 ratio in
bright light carries a chip gain (≈ 1.13 and ≈ 0.96) that the offset calibration cannot remove; TSL2591, the one
the defence holds, has none. Here the defence (WNN+QT 16σ, step frozen on the fold's training data) runs twice per
held-out fold, identical but for the calibration constants:
  offset  apx_pipeline.offset_constants: the offset calibration (`train`), as in frozen/<eval>/;
  gain    apx_pipeline.quantile_linear_constants: offset + gain per unit, fitted on the same training sessions by
          rank-paired quantiles (both units see the same light in a session), calibrated = (x − a) / b.
Both keep prelim_generic's rule of rounding the offset a to the channel's resolution.

prelim_generic.run_task hands the held-out fold only to the calibration named `train`, so both variants run under
that name and this process swaps prelim_generic.constants for the gain version (never the shared file). The
offset rows must equal frozen/<eval>/'s `train` rows: `summarize` checks it.

What the evaluations mean here: in `cross`/`cross_b` the training sessions hold both slots, so the fitted gain is
the chip's; in `primary`/`primary04` training is before the swap, so the fitted gain is the chip's times the slot's
and leaves the slot factor squared after the swap: a calibration done in one position, then moved.

Gain calibration rescales each unit's lattice; before quantization that is a leak of its own (BMP280
unfiltered 79 → 93 %), so only the quantized defence is run.

Usage:  python gain_calib.py run EVAL [MODEL ...] [--workers N]
        python gain_calib.py summarize
Output: gain_calib/<EVAL>/gain_<MODEL>.jsonl, gain_calib_summary.md
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import frozen_eval as F                      # noqa: E402

PG, PP, S, A = F.PG, F.PP, F.S, F.PG.A
EVALS = ['identity', 'primary', 'primary04', 'cross', 'cross_b']
MODELS = {'VEML7700': 8, 'TSL2591': 8, 'LTR390': 3}        # workers (LTR390 is chip-paced: long windows)
KINDS = ['offset', 'gain']
NAME = 'hyb_k16'
K = 16
OUT = os.path.join(HERE, 'gain_calib')
_offset_constants = PG.constants             # the shared module's own
GAIN = False                                 # set per task, in the forked worker


def round_offsets(c, res):
    """prelim_generic's rule: the offset a on the channel's lattice, the gain left as fitted."""
    for r, by in c.items():
        if res and res.get(r):
            for u in (1, 2):
                a, b = by[u]
                by[u] = (round(a / res[r]) * res[r], b)
    return c


def constants(calib, fold):
    """prelim_generic.constants, with the gain fit in place of the offset one when GAIN is set."""
    if not GAIN or calib != 'train':
        return _offset_constants(calib, fold)
    c = A.quantile_linear_constants(PG.CHUNKS, [b for b in PG.BLOCKS if b != fold], channels=PG.SPEC['rails'])
    return round_offsets(c, PG.RES)


def key(kind, fold):
    return f'{kind}|{fold}'


def work(task):
    global GAIN
    kind, steps, fold = task
    GAIN = kind == 'gain'
    rows = PG.run_task(((NAME, True, steps), 'train', [fold]))
    return [dict(r, calib_kind=kind, key=key(kind, fold)) for r in rows]


def done_keys(path):
    if not os.path.exists(path):
        return set()
    return {json.loads(l)['key'] for l in open(path) if l.strip()}


def run(eval_, model, workers, out_root=OUT):
    st = F.setup(eval_, model)
    PG.M_PERSIST = [16]
    PG.constants = constants
    d = os.path.join(out_root, eval_)
    os.makedirs(d, exist_ok=True)
    out = os.path.join(d, f'gain_{model}.jsonl')
    have = done_keys(out)
    tasks = []
    for fold in st['test']:
        sigma, _ = F.fold_params(st, fold, False)
        steps = {r: PG.step_for(sigma[r], K) for r in st['rails']}
        tasks += [(k, steps, fold) for k in KINDS if key(k, fold) not in have]
    print(f'{model} [{eval_}]: {len(tasks)} tasks ({len(have)} done)', flush=True)
    S.run_pool(work, tasks, out, workers)
    return out


# Summary
def load(out_root=OUT):
    import pandas as pd
    rows = []
    for ev in EVALS:
        d = os.path.join(out_root, ev)
        if os.path.isdir(d):
            for p in sorted(os.listdir(d)):
                if p.startswith('gain_') and p.endswith('.jsonl'):
                    rows += [dict(json.loads(l), eval=ev) for l in open(os.path.join(d, p)) if l.strip()]
    return pd.DataFrame(rows)


def reference(eval_, model):
    import pandas as pd
    p = os.path.join(F.FROZEN_OUT, eval_, f'prelim_{model}.jsonl')
    if not os.path.exists(p):
        return pd.DataFrame()
    d = pd.read_json(p, lines=True)
    return d[(d.config == NAME) & (d.calib == 'train')]


def skipped(r):
    """A row's `skipped` flag as a bool: pandas hands back numpy.bool_ or NaN, never a plain True."""
    v = r.get('skipped')
    return v is not None and v == v and bool(v)


def same(a, b, tol=1e-9):
    """Both skipped, or the same accuracy (read_json may move the last digit)."""
    if skipped(a) or skipped(b):
        return skipped(a) and skipped(b)
    return abs(float(a['acc']) - float(b['acc'])) <= tol


def reproduces(df, ref_of=reference):
    """[(eval, model, fold, attack, M, featset)] of offset rows that differ from frozen/<eval> (or have no twin)."""
    bad = []
    off = df[(df.calib_kind == 'offset') & df.attack.isin(['per_window', 'persist'])]   # paired_level has no acc
    for (ev, model), g in off.groupby(['eval', 'sensor'], sort=False):
        ref = ref_of(ev, model)
        for _, r in g.iterrows():
            m = ref[(ref.fold == r.fold) & (ref.attack == r.attack) & (ref.M == r.M) & (ref.featset == r.featset)] \
                if len(ref) else ref
            if not len(m) or not same(r.to_dict(), m.iloc[0].to_dict()):
                bad.append((ev, model, r.fold, r.attack, int(r.M), r.featset))
    return bad


def cell(g):
    """'eff (raw)' of one row, '—' if none or skipped."""
    if g.empty or skipped(g.iloc[0]):
        return '—'
    a = float(g.iloc[0].acc)
    return f'{100 * max(a, 1 - a):.1f}' + (f' (raw {100 * a:.1f})' if a < 0.5 else '')


def gains(const_json, rails):
    """'rail u1 b1 / u2 b2' of the fitted gains (const is {rail: {unit: [a, b]}})."""
    c = json.loads(const_json) if isinstance(const_json, str) else const_json
    if not c:
        return '—'
    return '; '.join(f"{r} {c[r]['1'][1]:.3f} / {c[r]['2'][1]:.3f}" for r in rails if r in c)


def summarize(out=os.path.join(HERE, 'gain_calib_summary.md'), out_root=OUT, ref_of=reference):
    df = load(out_root)
    L = ['# The defence with an offset + gain calibration', '',
         'WNN+QT 16σ, step frozen on the fold\'s training data; `offset` = the fixed defence\'s calibration (as frozen/), '
         '`gain` = offset + gain per unit from rank-paired quantiles of the same training sessions. Effective %, raw '
         'when below 50. cross/cross_b: the gain is fitted with both slots in training (the chip\'s); primary/'
         'primary04: before the swap (chip × slot), so its slot part comes back doubled after the swap. Read cross '
         'numbers against period_control_summary.md. Script: gain_calib.py.', '']
    if df.empty:
        L.append('No rows yet.')
    else:
        bad = reproduces(df, ref_of)
        n = int(((df.calib_kind == 'offset') & df.attack.isin(['per_window', 'persist'])).sum())
        L += [f'Reproduction: {n - len(bad)} of {n} offset rows equal frozen/<eval>\'s `train` rows.'
              + ('' if not bad else ' **Differ:** ' + ', '.join('/'.join(map(str, b)) for b in bad)), '']
        for model in dict.fromkeys(df.sensor):
            L += [f'## {model}', '', '| eval | test | featset | per window: offset | gain | M = 16: offset | gain | '
                  'fitted gain u1 / u2 |', '|---|---|---|---|---|---|---|---|']
            sub = df[df.sensor == model]
            for (ev, fold), g in sub.groupby(['eval', 'fold'], sort=False):
                for fs in ('shape', 'level', 'both'):
                    def pick(kind, attack, M):
                        return g[(g.calib_kind == kind) & (g.attack == attack) & (g.M == M) & (g.featset == fs)]
                    gr = g[g.calib_kind == 'gain']
                    rails = [r for r in json.loads(gr.iloc[0].const)] if len(gr) and gr.iloc[0].const not in (None, 'null') else []
                    L.append(f'| {ev} | {fold} | {fs} | {cell(pick("offset", "per_window", 1))} | '
                             f'{cell(pick("gain", "per_window", 1))} | {cell(pick("offset", "persist", 16))} | '
                             f'{cell(pick("gain", "persist", 16))} | '
                             f'{gains(gr.iloc[0].const, rails) if rails else "—"} |')
            L.append('')
    with open(out, 'w') as f:
        f.write('\n'.join(L).rstrip() + '\n')
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('eval', choices=EVALS)
    r.add_argument('models', nargs='*')
    r.add_argument('--workers', type=int)
    sub.add_parser('summarize')
    a = ap.parse_args(argv)
    if a.cmd == 'summarize':
        print(summarize())
        return 0
    PG.R.load_published('LPS22HB')
    PP.P = PG.P = PG.R.P
    S.check_swap_record()
    for m in a.models or list(MODELS):
        run(a.eval, m, a.workers or MODELS[m])
    return 0


if __name__ == '__main__':  # pragma: no cover
    sys.exit(main())
