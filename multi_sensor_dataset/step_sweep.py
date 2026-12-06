"""The QT step swept around 16σ for the four models whose defended number moved by tens of points between
the pooled and the frozen step: VCNL4040, LIS3MDL, ADXL343, MLX90393.

The pooled-against-frozen rows show: the swings are in the level and both feature sets, not
in shape; and the cells jump between three states, collapsed (one class for every window), below chance
(after the swap: the classifier follows the slot) and above chance (follows the chip). Effective accuracy
max(acc, 1 − acc) merges the last two, so this sweep reports raw accuracy and recall, and a state per cell.

Three axes, everything else held at the fixed defence (WNN+QT, calibration from the training data):

* `raw`: step = k · σ, σ frozen on each held-out fold's training data (frozen_eval.fold_params), k ∈ K_SWEEP;
* `snapped`: the same step rounded to the nearest nonzero multiple of the channel's resolution (its value
  lattice, prelim_generic.lattice_step), on the rails where the step is under SNAP_MAX_LSB resolutions. If
  `raw` is jagged and `snapped` smooth, the jumps come from where the bin edges fall on the sensor's own
  lattice (the same kind of leak as the dyadic Δ_T and the calibration constants); written only when the
  snapped step differs from the raw one;
* `seed`: k = SEED_K with the random-forest seed (and the persistent observer's draw) moved by SEEDS, the
  size of a jump that the step does not cause.

Every task runs under the config name `hyb_k16`: run_task seeds the persistent observer's RNG from the name,
so a name per step would change the draw with the step. The sweep's own columns say what ran. The
persistent observer runs at M = 16 only.

Usage:  python step_sweep.py run EVAL [MODEL ...] [--workers N]      EVAL ∈ primary, primary04, postx
        python step_sweep.py summarize [--holders]
Output: step_sweep/<EVAL>/sweep_<MODEL>.jsonl (+ _meta.json), step_sweep_summary.md; with --holders the models
        the fixed defence holds on (HOLDERS), to step_sweep_holders_summary.md
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import frozen_eval as F                      # noqa: E402

PG, PP, S = F.PG, F.PP, F.S
MODELS = {'VCNL4040': 12, 'MLX90393': 10, 'LIS3MDL': 3, 'ADXL343': 3}     # default workers (long windows: 3)
# The models the fixed defence holds on per window: never part of the default
# run, summarised apart (`summarize --holders`). BMP280 and LPS22HB hold too, but their temperature step is fixed.
HOLDERS = ['TSL2591', 'SGP40', 'VL53L0X', 'ENS160', 'TMAG5273']
HOLDERS_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'step_sweep_holders_summary.md')
HOLDERS_TITLE = '# QT step swept around 16σ on the models the fixed defence holds on'
TITLE = '# QT step swept around 16σ: VCNL4040, LIS3MDL, ADXL343, MLX90393'
EVALS = ['primary', 'primary04', 'postx']
K_SWEEP = [12, 13, 14, 15, 15.5, 16, 16.5, 17, 18, 20]
SEED_K = 16
SEEDS = [1, 2, 3, 4]
SNAP_MAX_LSB = 100
NAME = 'hyb_k16'
CALIB = 'train'
M_SWEEP = [16]
OUT = os.path.join(HERE, 'step_sweep')
BASE_SEED = None                             # the pipeline's seed, read in main() before the fork
FEATSETS = ['shape', 'level', 'both']


# The grid
def snap(step, res):
    """The step rounded to the nearest nonzero multiple of res; unchanged without a usable res, or when the
    step spans SNAP_MAX_LSB resolutions or more (the bins then hold so many levels that the edges hardly
    matter)."""
    if step is None or not res or step / res >= SNAP_MAX_LSB:
        return step
    return round(max(1, round(step / res)) * res, 12)


def steps_for(sigma, k, res, snapped=False):
    out = {}
    for r, s in sigma.items():
        st = PG.step_for(s, k)
        out[r] = snap(st, res.get(r)) if snapped else st
    return out


def in_lsb(steps, res):
    """Each rail's step in units of its resolution (None without one)."""
    return {r: (None if s is None or not res.get(r) else round(s / res[r], 4)) for r, s in steps.items()}


def plan(sigma, res):
    """[(variant, k, seed offset, steps)]: raw at every k, snapped where it differs, seeds at SEED_K."""
    out = []
    for k in K_SWEEP:
        raw = steps_for(sigma, k, res)
        out.append(('raw', k, 0, raw))
        sn = steps_for(sigma, k, res, snapped=True)
        if sn != raw:
            out.append(('snapped', k, 0, sn))
    out += [('seed', SEED_K, s, steps_for(sigma, SEED_K, res)) for s in SEEDS]
    return out


def key(variant, k, seed, fold):
    return f'{variant}|{k:g}|{seed}|{fold}'


def done_keys(path):
    if not os.path.exists(path):
        return set()
    return {json.loads(l)['sweep_key'] for l in open(path) if l.strip()}


# Running
def work(task):
    """One step on one held-out fold (in a forked worker: the module state is the parent's)."""
    variant, k, seed, steps, fold = task
    PG.P.SEED = BASE_SEED + seed
    rows = PG.run_task(((NAME, True, steps), CALIB, [fold]))
    tag = dict(sweep_variant=variant, sweep_k=k, sweep_seed=BASE_SEED + seed, sweep_key=key(variant, k, seed, fold),
               step_lsb=json.dumps(in_lsb(steps, PG.RES)), config=f'{variant}_k{k:g}_s{seed}')
    return [dict(r, **tag) for r in rows]


def run(eval_, model, workers, out_root=OUT):
    st = F.setup(eval_, model)
    PG.M_PERSIST = list(M_SWEEP)
    out_dir = os.path.join(out_root, eval_)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f'sweep_{model}.jsonl')
    have = done_keys(out)
    tasks, record = [], {}
    for fold in st['test']:
        sigma, record[fold] = F.fold_params(st, fold, False)
        for variant, k, seed, steps in plan(sigma, PG.RES):
            if key(variant, k, seed, fold) not in have:
                tasks.append((variant, k, seed, steps, fold))
    meta = dict(st['meta'], sweep=dict(eval=eval_, k=K_SWEEP, seed_k=SEED_K, seeds=SEEDS, base_seed=BASE_SEED,
                                       snap_max_lsb=SNAP_MAX_LSB, calib=CALIB, M=M_SWEEP, folds=record))
    with open(os.path.join(out_dir, f'sweep_{model}_meta.json'), 'w') as f:
        json.dump(meta, f, indent=1, default=str)
    print(f'{model} [{eval_}]: {len(tasks)} tasks ({len(have)} done)', flush=True)
    S.run_pool(work, tasks, out, workers)
    return out


# Summary
def state(acc, rec0, rec1):
    """collapsed: one class for (nearly) every window (one recall ≥ 0.95, the other ≤ 0.05); chip: raw ≥ 60 %;
    slot: raw ≤ 40 %; else chance. After the swap, raw counts against the unit labels, so below chance follows
    the slot; both recalls near 0 is a full inversion (slot), not a collapse."""
    if max(rec0, rec1) >= 0.95 and min(rec0, rec1) <= 0.05:
        return 'collapsed'
    if acc >= 0.60:
        return 'chip'
    if acc <= 0.40:
        return 'slot'
    return 'chance'


def load(out_root=OUT):
    import pandas as pd
    rows = []
    for ev in EVALS:
        d = os.path.join(out_root, ev)
        if not os.path.isdir(d):
            continue
        for p in sorted(os.listdir(d)):
            if p.startswith('sweep_') and p.endswith('.jsonl'):
                rows += [dict(json.loads(l), eval=ev) for l in open(os.path.join(d, p)) if l.strip()]
    return pd.DataFrame(rows)


ABBR = {'chip': 'ch', 'chance': 'cha', 'slot': 'sl', 'collapsed': 'co'}


def cell(r):
    return f"{100 * r['acc']:.1f} {r['rec0']:.2f}/{r['rec1']:.2f} {ABBR[state(r['acc'], r['rec0'], r['rec1'])]}"


def section(df, model, ev, fold, attack, M):
    sub = df[(df.sensor == model) & (df['eval'] == ev) & (df.fold == fold) & (df.attack == attack) & (df.M == M)]
    if 'skipped' in sub:
        sub = sub[sub.skipped != True]                                           # noqa: E712
    if sub.empty:
        return []
    fsets = [f for f in FEATSETS if f in set(sub.featset)]
    L = [f'| variant | k | step (resolutions) | ' + ' | '.join(fsets) + ' |', '|' + '---|' * (3 + len(fsets))]
    for (v, k, s), g in sub.groupby(['sweep_variant', 'sweep_k', 'sweep_seed'], sort=False):
        by = {r['featset']: r for _, r in g.iterrows()}
        lsb = ', '.join(f'{a} {b:g}' for a, b in json.loads(g.iloc[0]['step_lsb']).items() if b is not None) or '—'
        tag = v if v != 'seed' else f'seed {s}'
        L.append(f'| {tag} | {k:g} | {lsb} | ' + ' | '.join(cell(by[f]) if f in by else '' for f in fsets) + ' |')
    return L


def order(df):
    rank = {'raw': 0, 'snapped': 1, 'seed': 2}
    return df.assign(_r=df.sweep_variant.map(rank)).sort_values(['_r', 'sweep_k', 'sweep_seed']).drop(columns='_r')


STRADDLE = ['primary', 'primary04']           # trained before the swap, tested after: chip and slot separate


def counts(df, model, featset, evals=EVALS):
    """Per-window state counts over the raw steps and every fold of `evals`: how often the state changes."""
    sub = df[(df.sensor == model) & (df.attack == 'per_window') & (df.featset == featset) & (df.sweep_variant == 'raw')
             & df['eval'].isin(evals)]
    if sub.empty:
        return None
    st = [state(a, b, c) for a, b, c in zip(sub.acc, sub.rec0, sub.rec1)]
    return {s: st.count(s) for s in ('chip', 'chance', 'slot', 'collapsed') if st.count(s)}


def summarize(out=os.path.join(HERE, 'step_sweep_summary.md'), out_root=OUT, models=None, title=TITLE):
    """The summary of `models` (default: the four step-sensitive ones); rows of other models are left out."""
    models = list(MODELS) if models is None else list(models)
    df = load(out_root)
    if not df.empty:
        df = df[df.sensor.isin(models)]
    L = [title, '',
         'Raw accuracy % against the UNIT labels, recall unit 1 / unit 2, state: ch = chip (≥ 60), sl = slot '
         '(≤ 40; after the swap, below chance follows the position), co = collapsed (one class for every window: '
         'one recall ≥ 0.95, the other ≤ 0.05), '
         'cha = chance. WNN+QT, calibration from the training data, σ frozen on each fold\'s training data. '
         f'`raw` = k·σ; `snapped` = the same step on a multiple of the channel\'s resolution (rails under '
         f'{SNAP_MAX_LSB} resolutions); `seed k` = k = {SEED_K} with the forest seed moved. Script: step_sweep.py.', '']
    if df.empty:
        L.append('No rows yet.')
        open(out, 'w').write('\n'.join(L) + '\n')
        return out
    df = order(df)
    L += ['## Per-window states over the raw steps', '',
          'Straddle = primary + primary04 (trained before the swap, tested after: chip and slot are separate). '
          'postx trains and tests in the swapped layout, so there "ch" means separable, not attributable to the chip.',
          '', '| model | evals | ' + ' | '.join(FEATSETS) + ' |', '|---|---|' + '---|' * len(FEATSETS)]
    for m in models:
        for tag, evs in (('straddle', STRADDLE), ('postx', ['postx'])):
            c = [counts(df, m, f, evs) for f in FEATSETS]
            if any(c):
                L.append(f'| {m} | {tag} | ' + ' | '.join(', '.join(f'{k} {v}' for k, v in (x or {}).items()) for x in c) + ' |')
    for m in models:
        for ev in EVALS:
            for fold in sorted(set(df[(df.sensor == m) & (df['eval'] == ev)].fold)):
                for attack, M in (('per_window', 1), ('persist', 16)):
                    sec = section(df, m, ev, fold, attack, M)
                    if sec:
                        L += ['', f'## {m}, {ev}, test {fold}, {attack}' + (f' M = {M}' if M > 1 else ''), ''] + sec
    open(out, 'w').write('\n'.join(L) + '\n')
    return out


def main(argv=None):
    global BASE_SEED
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('eval', choices=EVALS)
    r.add_argument('models', nargs='*')
    r.add_argument('--workers', type=int)
    s = sub.add_parser('summarize')
    s.add_argument('--holders', action='store_true', help='the models the fixed defence holds on, to their own file')
    a = ap.parse_args(argv)
    if a.cmd == 'summarize':
        print(summarize(HOLDERS_OUT, models=HOLDERS, title=HOLDERS_TITLE) if a.holders else summarize())
        return 0
    PG.R.load_published('LPS22HB')
    PP.P = PG.P = PG.R.P
    BASE_SEED = PG.P.SEED
    S.check_swap_record()
    for m in a.models or list(MODELS):
        run(a.eval, m, a.workers or MODELS[m])
    return 0


if __name__ == '__main__':  # pragma: no cover
    sys.exit(main())
