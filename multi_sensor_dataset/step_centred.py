#!/usr/bin/env python3
"""step_centred.py: bins centred on the calibrated level, and the LIS3MDL without |B|, on the four step-sensitive models.

The tasks are step_importance.py's: VCNL4040, MLX90393, LIS3MDL, ADXL343; the six held-out folds (four trained across
the swap, two trained before it); no filter and WNN+QT at the ten steps of the sweep; offset calibration and σ from
the fold's training sessions. σ, the steps and the constants are read from the stored profiles, not recomputed. The
stream is built by prelim_generic.build_stream, unchanged; only the constants function is replaced for one variant.

Two variants:

* `standard`: the stream as stored. It is the control: its three forests (shape, level, shape + level) must equal the
  rows of the stored profile, or the task fails. It is rebuilt at every config for the LIS3MDL, which also gets the
  three forests on the field axes alone, without the norm rail |B| (in the cross folds with the slot, the period and
  the ceiling on those columns). For the other models it is rebuilt at no filter and at 16σ only, as the check.
* `centred`: the quantizer's grid is moved so that a bin is centred on the units' calibrated level. The centre of a
  rail is m = the mean over the two units of their training means on the calibrated rail (per training label, then
  over the labels, as apx_pipeline.offset_constants). It enters as a' = a + m·b in the calibration constants, after
  their rounding to the channel's resolution, so the standard quantizer's bin 0 is centred on m. m is one number
  per rail, the same for both units: the two outputs stay on one lattice. Each task checks that the constants the
  stream was built with are the stored ones plus m·b. With m = 0 the variant is the standard one (tested).
  The utility is the error against the stream that enters the quantizer; a common shift does not change it.

The ADXL343 is also run at 2, 4 and 8σ, both variants: its levels sit within a few mg of any centre and half a step is
22 mg or more from 12σ on, so the ten steps cannot show where centring stops holding.

Reading rule:

* Raw accuracy against the unit labels. A READING is a filtered task whose forest is 5 points or more from 50
  (trained before the swap) or 5 points or more further from 50 than the period base rate of its held-out fold
  (trained across it). Standard and centred are compared by their counts of
  readings; a difference between two cells under 8 points is not read (the seed effect on the magnetometers).
* A forest at 50 % is not the criterion for the centred quantizer: a constant output reads 50 without being privacy.
  The criterion is SAME STREAM: on the held-out windows of a rail, both units are flat in every window and sit in
  one bin, the same bin for both, in every held-out session. Where that holds on every rail there is nothing left
  to tell the units apart per window. The utility cost (MAE in noise floors) is given beside it.

Expected outcomes:

* ADXL343: same stream on every rail at every step from 12σ to 20σ, in all six folds. Not known for 2, 4 and 8σ.
* MLX90393 and LIS3MDL, trained before the swap: no help. Their level moves between the layouts by many steps, so
  a centre fitted before the swap is not the centre after it. Trained across the swap the training level is two
  levels, and its mean is the centre of neither.
* VCNL4040: not known. Unit 1 moves by about one step at the swap.
* LIS3MDL without |B|: not known; it might behave like the MLX90393.

Not run: a quantizer in which each unit centres on its OWN level and adds it back. Its two outputs would sit on
two lattices a constant apart, which the level features read.
A limit of the run without |B|: an adversary can compute a norm from the three defended axes; that is another
feature than the defended norm rail, and it is not fitted here.

Trained before the swap, the centred MLX90393 reads 49 to 53 % at every step. The cause is not a defended stream.
In the training layout its three field rails are flat in one bin for both units, so the forest learns nothing of the
field (recalls near 0.1 and 0.9, one side), and after the swap the units sit eight to fourteen bins apart. Every task
above tests in another layout than the one the centre was fitted in, or trains on two layouts at once, so none of
them can say whether centring holds for a sensor that stays where it was calibrated. Two evaluations can:
`identity` (s01 ↔ s02, before the swap) and `postx` (s03 ↔ s04, after it), each tested on a session of the layout it
was trained in. They run both variants at every config. σ and the constants are those of the fold's
training session, as frozen_eval computes them (there is no stored profile to read them from). The standard variant
is checked against the rows on file where there are any: `postx` at every step (step_sweep), `identity` without the
filter and at 16σ only; its other standard rows are new, on the path that reproduces those.

The criterion for these two evaluations:

* Per RAIL, not per model. The MLX90393's temperature rail follows the ambient and toggles in any layout, so "same
  stream on every rail" cannot hold for it. Expected: same stream on the three field rails at every step, in both
  folds of `identity` and of `postx`; not on temperature. VCNL4040: not known (its unit 2 sat on an edge).
* Where a rail is not the same stream, the forest decides, and it is read with its two recalls beside the accuracy:
  a forest near 50 % with recalls near 0 and 1 has learned one side, which is not a defended stream either.
  Every accuracy in the summary carries its recalls for that reason, on the first tasks too.

Usage:  step_centred.py run EVAL [MODEL ...] [--workers N]     EVAL ∈ primary, primary04, cross, cross_b, identity, postx
        step_centred.py summarize
Output: step_centred/profiles/<EVAL>/<MODEL>/<VARIANT>/<CONFIG>__<FOLD>.json, step_centred_summary.md
Queue:  step_centred/run_queue.sh
"""
import os
import sys
import json
import time
import argparse

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import step_importance as SI                 # noqa: E402

SP, PG, F, S, W = SI.SP, SI.PG, SI.F, SI.S, SI.W
STANDARD, CENTRED = 'standard', 'centred'
VARIANTS = [STANDARD, CENTRED]
NONORM = ['LIS3MDL']                         # the standard stream at every config, and the forests without the norm rail
CONTROL = ['clean', SI.ckey(SI.K_FIXED)]     # elsewhere the standard stream is rebuilt here only: the check of the path
SMALL_K = {'ADXL343': [2, 4, 8]}             # steps below the sweep: where centring stops holding
SAME_LAYOUT = ['identity', 'postx']          # tested in the layout of the training: no stored profile, both variants throughout
EVALS = SI.EVALS + SAME_LAYOUT
OUT_ROOT = os.path.join(HERE, 'step_centred')
OUT = os.path.join(OUT_ROOT, 'profiles')
SUMMARY = os.path.join(HERE, 'step_centred_summary.md')
CONST_TOL = 1e-9                             # the constants of a task against the stored ones (+ the centre)
SEED_BAND = 0.08                             # a difference between two cells under this is not read

STORED = {}                                  # {(ckey, fold): the stored profile of step_importance.py}
PARAMS = {}                                  # {fold: dict(sigma, const)}: the fold's frozen σ and its standard constants
REF = {}                                     # {(ckey, fold): {source: {featset: row}}}: the rows on file, where no profile is
MODEL = EVAL = SESSION = None


# The centre
def shifted(const, fold, centre):
    """The calibration constants with the bins' centre in them: a' = a + m·b per rail, so that calibrated − m is what
    the quantizer rounds. m (written into `centre`) is the mean over the two units of their training means on the
    calibrated rail, per training label and then over the labels."""
    train = {b for b in PG.BLOCKS if b != fold}
    for r in PG.SPEC['rails']:
        means = SI.A._unit_session_means(PG.CHUNKS, train, r)
        cal = []
        for u in (1, 2):
            a, b = const[r][u]
            got = [(d[u] - a) / b for d in means.values() if u in d]
            if not got:
                raise ValueError(f'{r}: no training sample of unit {u} for fold {fold}')
            cal.append(float(np.mean(got)))
        centre[r] = float(np.mean(cal))
        for u in (1, 2):
            a, b = const[r][u]
            const[r][u] = (a + centre[r] * b, b)
    return const


def check_constants(what, const, stored, centre):
    """The constants the stream was built with are the stored ones, plus the centre × the gain."""
    for r, units in const.items():
        for u, (a, b) in units.items():
            a0, b0 = stored[r][str(u)]
            want = a0 + centre.get(r, 0.0) * b0
            if abs(b - b0) > CONST_TOL or abs(a - want) > CONST_TOL * max(1.0, abs(want)):
                raise SP.Mismatch(f'{what} {r} unit {u}: constants ({a}, {b}) against ({want}, {b0})')
    return sorted(const)


def same_stream(prof):
    """{rail: both units flat in every held-out window and in one bin, the same bin, in every held-out session};
    None without a filter."""
    if prof['steps'] is None:
        return None
    out = {}
    for r in prof['rails']:
        flat = prof['flat']['test'][r]
        ok = flat['u1'] == 1.0 and flat['u2'] == 1.0
        for s in prof['test_sessions']:
            u1, u2 = (prof['levels'][r][s][u] or {} for u in ('u1', 'u2'))
            ok = ok and u1.get('n_bins') == 1 and u2.get('n_bins') == 1 and u1['bins'][0][0] == u2['bins'][0][0]
        out[r] = bool(ok)
    return out


# One task: one variant, one config, one held-out fold
def work(task):
    variant, ck, fold = task
    clean, stored = PARAMS[fold], STORED.get((ck, fold))
    t0 = time.time()
    seed = PG.P.SEED
    k = SI.k_of(ck)
    PG.SIGMA = clean['sigma']                            # the fold's frozen σ, as stored
    steps = None if k is None else stored['steps'] if stored else W.steps_for(clean['sigma'], k, PG.RES)
    cfg = ('clean', False, None) if k is None else (SI.NAME, True, steps)
    what = f'{MODEL} {EVAL} {variant} {ck} fold {fold}'
    SP.set_gain(ck)                                      # offset calibration, explicitly; it replaces PG.constants
    base, centre = PG.constants, {}
    if variant == CENTRED:
        PG.constants = lambda calib, f: shifted(base(calib, f), f, centre)
    try:
        X, meta, flats, utility, const = PG.build_stream(cfg, SI.CALIB, fold)
    finally:
        PG.constants = base
    checked = check_constants(what, const, clean['const'], centre)
    prefix = dict(PG.LAYOUT['prefix'])
    cols = list(X.columns)
    cmap = SP.column_map(cols, prefix)
    sub = SP.subsets(cmap)['featset']
    y = meta.device.values
    te = (meta.session == fold).values
    cross = SI.is_cross(EVAL)

    def forests(keep):
        out = {fs: [c for c in sub[fs] if keep(c)] for fs in SI.FEATSETS}
        rows = {fs: SP.fit_eval(X[cs].values[~te], y[~te], X[cs].values[te], y[te], seed) for fs, cs in out.items()}
        per = SI.period_block(X[out['both']].values, meta, SESSION, te, seed, rows['both']) if cross else None
        return rows, per
    rows, per = forests(lambda c: True)
    prof = dict(model=MODEL, eval=EVAL, variant=variant, ckey=ck, k=k, fold=fold, config=cfg[0], steps=steps,
                sigma=clean['sigma'], const=const, const_check=checked, centre=centre or None,
                rails=list(PG.SPEC['rails']), utility=utility, n_train=int((~te).sum()), n_test=int(te.sum()),
                n_features=len(cols), sessions=list(dict.fromkeys(SESSION)),
                test_sessions=list(dict.fromkeys(np.asarray(SESSION)[meta.chunk.values[te]])), featset=rows)
    if per:
        prof['period'] = per
    refs = {'step_importance': stored['featset']} if stored else REF.get((ck, fold), {})
    prof['reference'] = SI.check_rows(what, rows, refs) if variant == STANDARD else {}
    prof['levels'] = SI.level_positions(X, meta, SESSION, prefix, steps)
    prof['flat'] = SI.flat_fractions(flats, meta, te)
    prof['same_stream'] = same_stream(prof)
    if variant == STANDARD and MODEL in NONORM:
        norm = set(PG.SPEC['derived'])
        rows, per = forests(lambda c: cmap[c]['rail'] not in norm)
        prof['axes'] = dict(without=sorted(norm), featset=rows, **(dict(period=per) if per else {}))
    prof['seconds'] = round(time.time() - t0, 1)
    print(f"  done {variant:8s} {ck:6s} {fold:12s} both {rows['both']['acc']:.4f}"
          f"{' (the stored row)' if prof['reference'] else ''}, {prof['seconds']:.0f}s", flush=True)
    return prof


# Driver
def plan(model, variant, stored_cks, every=False):
    """The configs of one fold for a variant, no filter first and then by step. `every`: the standard variant at
    every config (a same-layout evaluation has no stored profile to stand for it)."""
    small = [SI.ckey(k) for k in SMALL_K.get(model, [])]
    if variant == CENTRED:
        cks = [ck for ck in stored_cks if ck != 'clean']
    else:
        cks = [ck for ck in stored_cks if every or model in NONORM or ck in CONTROL]
    return sorted(set(cks) | set(small), key=SI.ck_order)


def fold_constants(fold):
    """The standard constants of a fold as a stored profile holds them: {rail: {'1': [a, b], '2': [a, b]}}."""
    SP.set_gain('clean')
    const = PG.constants(SI.CALIB, fold)
    return {r: {str(u): list(const[r][u]) for u in (1, 2)} for r in PG.SPEC['rails']}


def run(eval_, model, workers=None, out_root=None, stored_root=None):
    global STORED, PARAMS, REF, MODEL, EVAL, SESSION
    if model not in SI.MODELS:
        raise SystemExit(f'{model}: not one of {SI.MODELS}')
    same = eval_ in SAME_LAYOUT
    stored = {} if same else SP.load_profiles(eval_, model, stored_root or SI.OUT)[0]
    if not same and 'clean' not in stored:
        raise SystemExit(f'{model} [{eval_}]: no unfiltered profile of step_importance.py on file.')
    st, SESSION = SI.setup(eval_, model)                 # loads the evaluation: the pipeline module's state
    STORED = {(ck, fold): p for ck, folds in stored.items() for fold, p in folds.items()}
    MODEL, EVAL = model, eval_
    if same:
        folds, cks = list(st['test']), ['clean'] + [SI.ckey(k) for k in SI.K_SWEEP]
        PARAMS = {f: dict(sigma=F.fold_params(st, f, False)[0], const=fold_constants(f)) for f in folds}
        REF = SI.references(eval_, model)
    else:
        folds, cks = sorted(stored['clean']), list(stored)
        PARAMS = {f: dict(sigma=stored['clean'][f]['sigma'], const=stored['clean'][f]['const']) for f in folds}
        REF = {}
    dirs = {}
    for variant in (VARIANTS if model in NONORM else VARIANTS[::-1]):     # the variant a model is run for comes first
        d = dirs[variant] = os.path.join(out_root or OUT, eval_, model, variant)
        os.makedirs(d, exist_ok=True)
        tasks = [(variant, ck, fold) for fold in folds for ck in plan(model, variant, cks, same)
                 if not os.path.exists(SP.task_file(d, ck, fold))]
        print(f'{model} [{eval_}] {variant}: {len(tasks)} tasks', flush=True)
        if tasks:
            SP.run_pool(work, tasks, d, min(workers or SI.WORKERS[model], len(tasks)))
    return dirs


# Reading back
def load(out_root=None, stored_root=None):
    """{model: {(eval, fold): {ckey: {standard, centred}}}}: the profiles of this script, and for `standard` the
    stored profile of step_importance.py wherever this script did not rebuild it."""
    root = out_root or OUT
    out = {}
    for m, folds in SI.load(stored_root).items():
        for key, profs in folds.items():
            for ck, p in profs.items():
                out.setdefault(m, {}).setdefault(key, {}).setdefault(ck, {})[STANDARD] = p
    for ev in EVALS:
        for m in SP.models_done(ev, root):
            for variant in VARIANTS:
                for ck, folds in SP.load_profiles(ev, os.path.join(m, variant), root)[0].items():
                    for fold, p in folds.items():
                        out.setdefault(m, {}).setdefault((ev, fold), {}).setdefault(ck, {})[variant] = p
    return {m: {key: {ck: out[m][key][ck] for ck in sorted(out[m][key], key=SI.ck_order)}
                for key in sorted(out[m], key=lambda t: (EVALS.index(t[0]), t[1]))}
            for m in SI.MODELS if m in out}


def base_rate(prof):
    return SI.period_base_rate(prof) if 'period' in prof else 0.5


def reading(prof, fs='both', rows=None):
    """A filtered task whose forest is 5 points or more further from 50 than its fold's uninformed value."""
    acc = (rows or prof['featset'])[fs]['acc']
    return prof['steps'] is not None and abs(acc - 0.5) - (base_rate(prof) - 0.5) >= SI.CHANCE_BAND - 1e-12


def cost(prof):
    """The largest MAE over the rails, in noise floors (— without a filter or a noise floor)."""
    v = [x for k, x in prof['utility'].items() if k.startswith('mae_sigma_') and x is not None]
    return f'{max(v):.1f}' if v and prof['steps'] is not None else '—'


def acc_cells(rows):
    """Raw accuracy of the three forests, each with its two recalls in % (unit 1, unit 2): a forest at 50 with
    recalls near 0 and 100 has learned one side."""
    return ' / '.join(f"{100 * rows[fs]['acc']:.1f} [{100 * rows[fs]['rec0']:.0f}, {100 * rows[fs]['rec1']:.0f}]"
                      for fs in ('both', 'shape', 'level'))


def stream_cell(prof):
    same = prof.get('same_stream')
    if same is None:
        return '—'
    off = [r for r, ok in same.items() if not ok]
    return 'every rail' if not off else 'not on ' + ', '.join(off)


def counts(folds):
    """Per training (in the test's layout / before / across the swap): filtered tasks with both variants, readings
    of each (shape + level forest), and centred tasks with the same stream on every rail."""
    out = {}
    for (ev, _), profs in folds.items():
        c = out.setdefault('in the same layout' if ev in SAME_LAYOUT else 'across the swap' if SI.is_cross(ev)
                           else 'before the swap', dict(tasks=0, standard=0, centred=0, same=0))
        for ck, v in profs.items():
            if ck == 'clean' or len(v) < 2:
                continue
            c['tasks'] += 1
            c['standard'] += reading(v[STANDARD])
            c['centred'] += reading(v[CENTRED])
            c['same'] += all(v[CENTRED]['same_stream'].values())
    return out


def summarize(out=SUMMARY, out_root=None, stored_root=None):
    data = load(out_root, stored_root)
    L = ['# Bins centred on the calibrated level, and the LIS3MDL without |B|\n',
         'Raw accuracy % per window against the unit labels, shape + level / shape / level, each with its two '
         'recalls in % in brackets (unit 1, unit 2). Trained before the swap, '
         'below 50 follows the slot; trained across it, read a number against the period base rate of its fold. '
         '`standard` is the stream of step_importance.py; `centred` moves the quantizer\'s grid so that a bin is '
         'centred on the units\' calibrated training level. Same stream: on the held-out windows both units are flat '
         'in one bin, the same for both. Cost: the largest MAE over the rails, in noise floors. A reading is a '
         'forest 5 points or more further from 50 than the fold\'s uninformed value. Script: step_centred.py.\n',
         '## Readings and identical streams\n']
    rows = [[m, tr, str(c['tasks']), str(c['standard']), str(c['centred']), str(c['same'])]
            for m, folds in data.items() for tr, c in counts(folds).items() if c['tasks']]
    L += SI.table(['model', 'trained', 'filtered tasks', 'readings, standard', 'readings, centred',
                   'centred: same stream on every rail'], rows) + ['']
    for m, folds in data.items():
        L += [f'## {m}\n']
        for profs in folds.values():
            done = {ck: v for ck, v in profs.items() if CENTRED in v}
            if not done:
                continue
            first = next(iter(done.values()))[CENTRED]
            rate = f", period base rate {100 * base_rate(first):.1f} %" if 'period' in first else ''
            L += [f'**{SI.fold_title(first)}{rate}**\n']
            rows = [[SI.col_title(ck), acc_cells(v[STANDARD]['featset']) if STANDARD in v else '—',
                     acc_cells(v[CENTRED]['featset']), stream_cell(v[CENTRED]),
                     cost(v[STANDARD]) if STANDARD in v else '—', cost(v[CENTRED])] for ck, v in done.items()]
            L += SI.table(['step', 'standard', 'centred', 'centred: same stream', 'cost, standard', 'cost, centred'],
                          rows) + ['']
        axes = {key: {ck: v[STANDARD] for ck, v in profs.items() if 'axes' in v.get(STANDARD, {})}
                for key, profs in folds.items()}
        if any(axes.values()):
            L += [f'### {m} without its norm rail\n',
                  'The standard stream; the three forests on every rail, and on the rails without the norm. Across '
                  'the swap, the excess of the shape + level forest over the slot + period ceiling beside each.\n']
            for profs in axes.values():
                if not profs:
                    continue
                first = next(iter(profs.values()))
                L += [f"**{SI.fold_title(first)}, without {', '.join(first['axes']['without'])}**\n"]
                rows = []
                for ck, p in profs.items():
                    ex = [f"{100 * q['period']['excess']:+.1f}" if 'period' in q else '—' for q in (p, p['axes'])]
                    rows.append([SI.col_title(ck), acc_cells(p['featset']), acc_cells(p['axes']['featset'])] + ex)
                L += SI.table(['config', 'every rail', 'without the norm', 'excess, every rail',
                               'excess, without the norm'], rows) + ['']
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
    F.PP.P = PG.P = PG.R.P
    S.check_swap_record()
    failed = []
    for m in a.models or SI.MODELS:
        try:
            run(a.eval, m, a.workers)
        except Exception as e:                         # the queue goes on; the model is named in the log
            failed.append(m)
            print(f'FAILED {m} [{a.eval}]: {type(e).__name__}: {e}', flush=True)
    return 1 if failed else 0


if __name__ == '__main__':  # pragma: no cover
    sys.exit(main())
