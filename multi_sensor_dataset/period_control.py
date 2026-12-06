#!/usr/bin/env python3
"""
period_control.py: how much of a cross-swap number can come from the slot alone

swap_eval's `cross` / `cross_b` modes train on one session from each side of the swap, so each unit is seen in
both slots. But with two layouts the period fixes the layout (s01, s02: layout 1; s03, s04: layout 2), so the
unit label is slot XOR period: a classifier that tells the periods apart can rebuild the unit from the slot
signature alone ("slot A before, slot B after = unit 1"). A cross number is therefore an upper bound on what the
chip carries, not a measurement of it.

This control fits, on exactly the cross folds and windows (same stream, same features, same forest), three
labels per window:
  unit    the cross-mode label itself (device);
  slot    device XOR period: the slot the window was recorded in;
  period  before (s01, s02) or after (s03, s04) the swap, both units pooled (each fold holds both, balanced).
If the classifier only had slot and period, its unit accuracy could reach the XOR ceiling
  ceil = s·p + (1 − s)(1 − p),   s, p the effective slot and period accuracies
(independent errors assumed; correlated errors lower the real ceiling). A unit accuracy above ceil is evidence of
a chip component; at or below it, none. A unit accuracy at chance is clean either way.

Configs: clean with calibration none and train, and the defence hyb_k16 with calibration train and the
step frozen on the fold's training data (frozen_eval.fold_params), per window, featsets shape / level / both.

Usage:  python period_control.py run MODE [MODEL ...] [--workers N]      MODE ∈ cross, cross_b
        python period_control.py summarize
Output: period_control/<MODE>/period_<MODEL>.jsonl, period_control_summary.md
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import frozen_eval as F                      # noqa: E402

PG, PP, S, E, A = F.PG, F.PP, F.S, F.E, F.PG.A
MODES = ['cross', 'cross_b']
LIGHT = ['VEML7700', 'TSL2591', 'APDS9960', 'VCNL4040', 'LTR390']
TASKS = [('clean', 'none'), ('clean', 'train'), ('hyb_k16', 'train')]
LABELS = ['unit', 'slot', 'period']
FEATSETS = ['shape', 'level', 'both']
K = 16
OUT = os.path.join(HERE, 'period_control')
LOAD_MODE = '_period_sessions'               # a cross mode without its relabelling: chunks keep their session
ST, SESSION = None, None                     # set in run() before the fork


# Labels and the ceiling
def labels(meta, session, pre=tuple(S.PRE)):
    """{unit, slot, period} per window: period 1 = after the swap; slot = device XOR period."""
    unit = meta.device.values.astype(int)
    period = np.array([s not in pre for s in session], int)[meta.chunk.values]
    return dict(unit=unit, slot=unit ^ period, period=period)


def ceiling(s, p):
    """The XOR ceiling from effective slot and period accuracies (fractions)."""
    return s * p + (1 - s) * (1 - p)


def eff(a):
    return max(a, 1 - a)


# Running
def setup(mode, model):
    """Load the mode's four sessions unrelabelled, remember each chunk's session, then relabel to the fold groups
    exactly as the mode does. Returns (st, session per chunk)."""
    md = S.MODES[mode]
    S.MODES[LOAD_MODE] = dict(md, groups=None, test=list(md['sessions']))
    try:
        st = F.setup(LOAD_MODE, model)
    finally:
        S.MODES.pop(LOAD_MODE, None)
    session = [c['label'] for c in st['chunks']]
    S.relabel(st['chunks'], md['groups'])
    st['test'] = list(md['test'])
    PG.BLOCKS = list(md['test'])             # constants('train', fold) picks its training blocks from BLOCKS
    return st, session


def config(name, fold):
    if name == 'clean':
        return ('clean', False, None)
    sigma, _ = F.fold_params(ST, fold, False)
    return (name, True, {r: PG.step_for(sigma[r], K) for r in ST['rails']})


def key(name, calib, fold):
    return f'{name}|{calib}|{fold}'


def work(task):
    """One (config, calibration, held-out fold): three labels × three feature sets."""
    name, calib, fold = task
    X, meta, _, _, _ = PG.build_stream(config(name, fold), calib, fold)
    prefixes = [PG.LAYOUT['prefix'][r] for r in PG.SPEC['rails']]
    Xv = {k: X[v].values for k, v in E.views(list(X.columns), prefixes).items()}
    lab = labels(meta, SESSION)
    te = (meta.session == fold).values
    tr = ~te
    rows = []
    for lb in LABELS:
        y = lab[lb]
        for fs in FEATSETS:
            r = A.fit_eval(Xv[fs][tr], y[tr], Xv[fs][te], y[te], PG.P.SEED)
            rows.append(dict(sensor=PG.MODEL, config=name, calib=calib, fold=fold, label=lb, featset=fs,
                             key=key(name, calib, fold), n_train=int(tr.sum()), **r))
    return rows


def done_keys(path):
    if not os.path.exists(path):
        return set()
    return {json.loads(l)['key'] for l in open(path) if l.strip()}


def run(mode, model, workers, out_root=OUT):
    global ST, SESSION
    ST, SESSION = setup(mode, model)
    d = os.path.join(out_root, mode)
    os.makedirs(d, exist_ok=True)
    out = os.path.join(d, f'period_{model}.jsonl')
    have = done_keys(out)
    tasks = [(n, c, f) for f in ST['test'] for n, c in TASKS if key(n, c, f) not in have]
    print(f'{model} [{mode}]: {len(tasks)} tasks ({len(have) // (len(LABELS) * len(FEATSETS))} done)', flush=True)
    S.run_pool(work, tasks, out, workers)
    return out


# Summary
def reference(sensor, mode):
    """The cross run's per-window rows of this model: clean from swap/<mode>, the defence ONLY from
    frozen/<mode> (swap/<mode> also holds hyb_k16 rows, with the pooled step)."""
    import pandas as pd
    out = []
    for d, frozen in ((os.path.join(S.SWAP_OUT, mode), False), (os.path.join(F.FROZEN_OUT, mode), True)):
        p = os.path.join(d, f'prelim_{sensor}.jsonl')
        if os.path.exists(p):
            out += [r for r in map(json.loads, filter(str.strip, open(p)))
                    if r['attack'] == 'per_window' and (r['config'] != 'clean') == frozen]
    return pd.DataFrame(out)


def reproduces(df, ref_of=reference, tol=1e-9):
    """[(sensor, mode, config, calib, fold, featset, ours, theirs)] for unit cells that differ from the cross run
    (theirs None when it has no such row). Empty = every unit-label cell is the cross run's number."""
    bad = []
    unit = df[df.label == 'unit']
    for (sensor, mode), g in unit.groupby(['sensor', 'mode'], sort=False):
        ref = ref_of(sensor, mode)
        for _, r in g.iterrows():
            m = ref[(ref.config == r.config) & (ref.calib == r.calib) & (ref.fold == r.fold)
                    & (ref.featset == r.featset)] if len(ref) else ref
            theirs = float(m.acc.iloc[0]) if len(m) else None
            if theirs is None or abs(theirs - r.acc) > tol:
                bad.append((sensor, mode, r.config, r.calib, r.fold, r.featset, float(r.acc), theirs))
    return bad


def load(out_root=OUT):
    import pandas as pd
    rows = []
    for mode in MODES:
        d = os.path.join(out_root, mode)
        if os.path.isdir(d):
            for p in sorted(os.listdir(d)):
                if p.startswith('period_') and p.endswith('.jsonl'):
                    rows += [dict(json.loads(l), mode=mode) for l in open(os.path.join(d, p)) if l.strip()]
    return pd.DataFrame(rows)


def cells(df):
    """One dict per (sensor, mode, config, calib, fold, featset) holding all three labels."""
    out = []
    for k, g in df.groupby(['sensor', 'mode', 'config', 'calib', 'fold', 'featset'], sort=False):
        by = {r['label']: r for _, r in g.iterrows()}
        if set(by) != set(LABELS):
            continue
        u, s, p = (eff(by[x]['acc']) for x in LABELS)
        c = ceiling(s, p)
        out.append(dict(zip(['sensor', 'mode', 'config', 'calib', 'fold', 'featset'], k), unit=u, unit_raw=by['unit']['acc'],
                        slot=s, period=p, ceil=c, excess=u - c))
    return out


def summarize(out=os.path.join(HERE, 'period_control_summary.md'), out_root=OUT, ref_of=reference):
    df = load(out_root)
    L = ['# Period control for the cross-swap modes', '',
         'Per window, effective accuracy %. unit = the cross-mode number; slot and period = the same forest on the same '
         'windows with the slot (device XOR period) or the period (before / after the swap) as label; ceil = '
         's·p + (1 − s)(1 − p), what slot + period alone can give the unit label; excess = unit − ceil (pp). '
         'Excess well above 0 = a chip component; ≤ 0 = none shown. Script: period_control.py.', '']
    if df.empty:
        L.append('No rows yet.')
    else:
        bad = reproduces(df, ref_of)
        L += ['## Reproduction: unit-label cells against the cross run', '',
              f'{len(df[df.label == "unit"]) - len(bad)} of {len(df[df.label == "unit"])} unit cells equal the cross run\'s '
              'per-window row.' + ('' if not bad else ' **Differ (do not use these models\' rows):**'), '']
        L += [f'- {b[0]} {b[1]} {b[2]}|{b[3]} {b[4]} {b[5]}: ours {100 * b[6]:.2f}, cross run '
              + ('none' if b[7] is None else f'{100 * b[7]:.2f}') for b in bad]
        L.append('')
        rows = cells(df)
        for sensor in dict.fromkeys(r['sensor'] for r in rows):
            L += [f'## {sensor}', '', '| mode | config | calib | test | featset | unit | slot | period | ceil | excess |',
                  '|---|---|---|---|---|---|---|---|---|---|']
            for r in rows:
                if r['sensor'] == sensor:
                    L.append(f"| {r['mode']} | {r['config']} | {r['calib']} | {r['fold']} | {r['featset']} | "
                             f"{100 * r['unit']:.1f} | {100 * r['slot']:.1f} | {100 * r['period']:.1f} | "
                             f"{100 * r['ceil']:.1f} | {100 * r['excess']:+.1f} |")
            L.append('')
    with open(out, 'w') as f:
        f.write('\n'.join(L).rstrip() + '\n')
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('mode', choices=MODES)
    r.add_argument('models', nargs='*')
    r.add_argument('--workers', type=int, default=4)
    sub.add_parser('summarize')
    a = ap.parse_args(argv)
    if a.cmd == 'summarize':
        print(summarize())
        return 0
    PG.R.load_published('LPS22HB')
    PP.P = PG.P = PG.R.P
    S.check_swap_record()
    for m in a.models or LIGHT:
        run(a.mode, m, a.workers)
    return 0


if __name__ == '__main__':  # pragma: no cover
    sys.exit(main())
