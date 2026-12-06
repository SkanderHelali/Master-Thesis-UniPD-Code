#!/usr/bin/env python3
"""
neural_rate.py — the networks of neural_adversary.py with the sample rate taken out of the stream

Two defended cells of the MSA311 read more than the forest (neural_cells.tsv). The MSA311 paces itself and its
windows are cut in sample index, so that excess is not attributed before the rate is taken out. This script trains
the same networks on the two resampled streams of rate_control.py:

    index         no resampling. Built only (--build-only): its forest rows must equal the frozen reference rows
                  in the three feature sets, which shows that calibrating before the build changes nothing. Its
                  network rows are those of neural/<EVAL>/nn_<MODEL>.jsonl and are not trained again;
    common_grid   both units interpolated onto one grid at the pair's mean rate: the rate is gone;
    interp_only   both units resampled by the factor unit 1 takes in common_grid: the same smoothing, the rate
                  gap kept. A change that common_grid shows and interp_only does not is the rate's.

What is neural_adversary.py's, unchanged and by import: the recorder and the window cache, the split, the scales,
the networks, the training, the scoring, the gate. Its `build_task` runs here with three of the names it looks up
replaced for the time of the build (`substituted`):
* `signature_profile.build`: the constants are estimated on the unresampled training chunks, applied before the
  resampling (`rate_control.transform`), and the stream is built with calibration `none`, as rate_control.stream
  does. `prelim_generic.constants` would otherwise estimate them from the resampled chunks;
* `n_windows`: counted on the resampled chunks, which the window cache is sized from;
* `forest_rows`: the forest on the full training set must equal a reference row where one exists (every feature
  set on `index`; the shape set of rate_control/<EVAL>/prelim_<MODEL>.jsonl on a resampled stream, for the
  evaluations rate_control ran). Elsewhere the row is new and says so (`reproduces: None`).

Scope: every (view, network) of the model that has a cell reading more on that evaluation, read from
neural_cells.tsv. The unfiltered cells are trained first; a defended cell is trained only where the same network,
view and fold has power on this control's own unfiltered stream (`neural_gates.cells`, the rule of the gate table).

Usage:  python neural_rate.py EVAL MODEL CONTROL [--seeds 3] [--folds a,b] [--updates N] [--every N] [--workers N]
            [--build-only] [--keep-cache] [--out DIR]
        python neural_rate.py EVAL MODEL CONTROL --report
Output: neural/rate/<CONTROL>/<EVAL>/nn_<MODEL>.jsonl (neural_adversary's rows + `rate_control`, `rates`, `fs`),
        neural/rate/<CONTROL>/<EVAL>/nn_<MODEL>_meta.json; window caches under neural/cache/rate/ (ignored by git)
"""
import os
import csv
import sys
import json
import shutil
import argparse
import contextlib

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import neural_adversary as N                 # noqa: E402
import neural_gates as G                     # noqa: E402
import rate_control as RC                    # noqa: E402
import summarize_neural as SN                # noqa: E402

F, V, SP, PG, PP, S, A, E = N.F, N.V, N.SP, N.PG, N.PP, N.S, N.A, N.E
CONTROLS = ['index', 'common_grid', 'interp_only']
MODELS = [m for m in RC.MODELS if m not in SP.GAIN_MODELS]     # rate_control.transform applies an offset, not the gain twin
OUT = os.path.join(N.OUT, 'rate')
CACHE = os.path.join(N.OUT, 'cache', 'rate')
CELLS = os.path.join(HERE, SN.CELLS)
WORKERS = 2                                  # the chip-paced models have long windows

# set before the build pool is forked, inherited by the workers
CONTROL = None
RATES = {}                                   # {session: {unit: Hz}}
REFS = {}                                    # {(config, fold, featset): the reference row the forest must equal}


# Scope and references
def scope(model, path=CELLS):
    """{evaluation: [(view, net), ...]}: the combinations of the model that have a cell reading more."""
    out = {}
    with open(path, newline='') as f:
        for l in csv.DictReader(f, delimiter='\t', quoting=csv.QUOTE_NONE):
            if l['model'] == model and l['reading'] == SN.MORE and (l['view'], l['net']) not in out.get(l['eval'], []):
                out.setdefault(l['eval'], []).append((l['view'], l['net']))
    return out


def expected(control, eval_, featset):
    """Whether a reference row exists that the forest on the full training set must equal."""
    return control == 'index' or (featset == RC.FEATSET and eval_ in RC.EVALS)


def references(eval_, model, control, streams):
    """{(config, fold, featset): row}: the frozen reference rows for `index`, rate_control's rows of the same
    control (trained and tested on it) for a resampled stream."""
    out = {}
    if control == 'index':
        for s in streams.values():
            for (_, fold, attack, fs, _), r in SP.reference_rows(eval_, model, s['ckey'], s['config'], N.CALIB).items():
                if attack == 'per_window':
                    out[(s['config'], fold, fs)] = r
        return out
    for r in N.read_rows(os.path.join(RC.OUT, eval_, f'prelim_{model}.jsonl')):
        if r['control'] == control == r['train_stream']:
            out[(r['config'], r['fold'], RC.FEATSET)] = r
    return out


# The three names neural_adversary.build_task looks up, for a resampled stream
def transformed(const):
    """The pipeline's chunks, calibrated with `const` and resampled for the control, one alive at a time."""
    rails, fs = PG.SPEC['rails'], PG.SPEC['fs']
    return RC.Transformed(PG.CHUNKS, lambda c: RC.transform(c, const, rails, RATES, CONTROL, fs))


def n_windows(st):
    """The windows the builder will cut: counted on the resampled chunks (a chunk's length does not depend on the
    calibration constants)."""
    ws, ss = N.window_grid(st)
    return sum(len(A.window_starts(len(c[st['rails'][0]]), ws, ss)) for c in transformed(None))


def build(ckey, cfg, calib, fold):
    """signature_profile.build for the control's stream: (X, meta, const_info, utility, prefix map). The constants
    come from the unresampled chunks and are applied before the resampling; the stream is built with `none`."""
    SP.set_gain(ckey)
    const = PG.constants(calib, fold)
    old = PG.CHUNKS
    PG.CHUNKS = transformed(const)
    try:
        X, meta, _, utility, _ = PG.build_stream(cfg, 'none', None)
    finally:
        PG.CHUNKS = old
    return X, meta, {r: {u: const[r][u] for u in (1, 2)} for r in PG.SPEC['rails']}, utility, dict(PG.LAYOUT['prefix'])


def forest_rows(X, prefix, meta, fit, val, test, base, stream, fold, config):
    """neural_adversary.forest_rows, with the identity check where a reference row exists (`expected`) and a row
    marked as new (`reproduces: None`) where none does. The comparator is the same: the forest on the fit windows."""
    y, seed, rows = meta.device.values, PG.P.SEED, []
    for fs, cols in E.views(list(X.columns), list(prefix.values())).items():
        Xv = X[cols].values
        got = A.fit_eval(Xv[~test], y[~test], Xv[test], y[test], seed)
        check = expected(CONTROL, base['eval'], fs)
        ref = REFS.get((config, fold, fs))
        if check and (ref is None or not V.same(got, ref)):
            raise N.Mismatch(f"{base['model']} {CONTROL} {stream} fold {fold} {fs}: {got['acc']}/{got['n_test']}/"
                             f"{got['n_correct']} against reference "
                             f"{None if ref is None else (ref['acc'], ref['n_test'], ref['n_correct'])}")
        clf = A.rf(seed).fit(Xv[fit], y[fit])
        pred = clf.predict(Xv[test])
        proba = clf.predict_proba(Xv[test])[:, list(clf.classes_).index(1)]
        n = len(y)
        rows.append(dict(base, net='forest', view=fs, seed=seed, key=N.key('forest', stream, fs, seed, fold),
                         reproduces=True if check else None, full_acc=got['acc'], **N.cell(pred, y[test]),
                         val_acc=float((clf.predict(Xv[val]) == y[val]).mean()),
                         **N.votes(N.full(n, test, pred, -1), N.full(n, test, proba, float('nan')), meta, fold, config)))
    return rows


@contextlib.contextmanager
def substituted():
    """While open, neural_adversary.build_task builds the control's stream (see the head of this file)."""
    old = N.n_windows, SP.build, N.forest_rows
    N.n_windows, SP.build, N.forest_rows = n_windows, build, forest_rows
    try:
        yield
    finally:
        N.n_windows, SP.build, N.forest_rows = old


# Driver
def train(tasks, fout, device, updates, every):
    """Train the cells `tasks` [(stream, fold, view, net, seed)] one at a time and write a row each."""
    loaded = (None, None)
    for stream, fold, view, net, seed in tasks:
        if loaded[0] != (stream, fold):
            loaded = ((stream, fold), N.load_cache(stream, fold))
        r = N.nn_row(loaded[1], net, view, seed, device, updates, every, None)
        fout.write(json.dumps(r) + '\n')
        fout.flush()
        print(f"  {r['key']:44s} eff {100 * r['eff']:5.1f} raw {100 * r['acc']:5.1f} last {100 * r['last_eff']:5.1f} "
              f"val {100 * r['val_acc']:5.1f} best@{r['best_update']} [{r['seconds']:.0f}s]", flush=True)


def run(eval_, model, control, n_seeds=N.N_SEEDS, folds=None, updates=N.UPDATES, every=N.EVERY, workers=None,
        keep_cache=False, build_only=False, out_root=OUT, cache_root=CACHE):
    global CONTROL, RATES, REFS
    if model not in MODELS:
        raise SystemExit(f'{model}: not a chip-paced model with an offset calibration ({", ".join(MODELS)}).')
    if control == 'index' and not build_only:
        raise SystemExit('index: built only (--build-only). Its network rows are the stored ones of neural/<EVAL>/.')
    cells = scope(model).get(eval_, [])
    st = F.setup(eval_, model)
    st['model'] = model
    N.ST = SP.ST = st
    CONTROL = control
    RATES = {s: {int(u): float(v) for u, v in r.items()} for s, r in st['meta']['measured_rate_hz'].items()}
    d = os.path.join(out_root, control, eval_)
    N.CACHE = os.path.join(cache_root, control, eval_, model)
    os.makedirs(N.CACHE, exist_ok=True)
    out = os.path.join(d, f'nn_{model}.jsonl')
    done = N.DONE = {r['key'] for r in N.read_rows(out)}
    streams = N.streams_of(model)
    REFS = references(eval_, model, control, streams)
    seeds = [PG.P.SEED + i for i in range(n_seeds)]
    record, builds, trainings = {}, [], []
    for fold in [f for f in st['test'] if folds is None or f in folds]:
        param, record[fold] = F.fold_params(st, fold, False)
        for stream, s in streams.items():
            todo = [] if build_only else [(stream, fold, view, net, seed) for view, net in cells for seed in seeds
                                          if N.key(net, stream, view, seed, fold) not in done]
            forest_done = all(N.key('forest', stream, fs, PG.P.SEED, fold) in done for fs in N.FEATSETS)
            trainings += todo
            cfg = N.stream_cfg(st, s['config'], param)
            stamp = N.stamp_of(st, [record[fold], control, RATES], cfg)
            if not forest_done or (todo and not N.cache_ok(stream, fold, stamp)):
                builds.append((stream, s['ckey'], cfg, fold, param, stamp))
    neural = dict(eval=eval_, streams=streams, updates=updates, every=every, batch=N.BATCH, lr=N.LR,
                  weight_decay=N.WEIGHT_DECAY, val_frac=N.VAL_FRAC, m_vote=N.M_VOTE, sigma_source='train',
                  ws_source='pooled', rate_control=control, rates=RATES, fs=PG.SPEC['fs'], scope=cells)
    meta_path = os.path.join(d, f'nn_{model}_meta.json')
    meta = dict(st['meta'], neural=dict(neural, folds=record))
    meta['neural']['folds'] = {**N.check_resume(meta_path, meta, len(done)), **record}
    os.makedirs(d, exist_ok=True)
    with open(meta_path + '.tmp', 'w') as f:
        json.dump(meta, f, indent=1, default=str)
    os.replace(meta_path + '.tmp', meta_path)
    N.TAG.clear()
    N.TAG.update(eval=eval_, sigma_source='train', ws_source='pooled', rate_control=control, rates=RATES, fs=PG.SPEC['fs'])
    print(f"{model} [{eval_}, {control}]: fs={PG.SPEC['fs']:.3f} rates={RATES}; {len(builds)} streams to build, "
          f"{len(trainings)} trainings at most ({len(done)} rows done)", flush=True)
    if builds:
        with substituted():
            V.run_pool(N.build_task, builds, out, min(workers or WORKERS, len(builds)))
    if trainings:
        device = N.device_of()
        with open(out, 'a') as fout:
            train([t for t in trainings if t[0] == 'clean'], fout, device, updates, every)
            lines = G.cells(eval_, model, N.read_rows(out))
            power = {(l['view'], l['net'], l['fold']) for l in lines if l['status'] == 'gated'}
            for l in lines:
                if (l['view'], l['net']) in cells and l['status'] != 'gated' and (folds is None or l['fold'] in folds):
                    print(f"  defended {l['view']} {l['net']} {l['fold']}: not trained ({l['status']}: {l['why']})", flush=True)
            train([t for t in trainings if t[0] == 'defended' and (t[2], t[3], t[1]) in power], fout, device, updates, every)
    if not keep_cache:
        shutil.rmtree(N.CACHE, ignore_errors=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('eval', choices=N.EVALS)
    ap.add_argument('model', choices=MODELS)
    ap.add_argument('control', choices=CONTROLS)
    ap.add_argument('--folds')
    ap.add_argument('--seeds', type=N.positive, default=N.N_SEEDS,
                    help=f'fewer than {N.N_SEEDS} gate nothing: no defended cell is trained')
    ap.add_argument('--updates', type=N.positive, default=N.UPDATES)
    ap.add_argument('--every', type=N.positive, default=N.EVERY)
    ap.add_argument('--workers', type=int)
    ap.add_argument('--build-only', action='store_true', help='the streams and their forest rows only (stage 0)')
    ap.add_argument('--keep-cache', action='store_true')
    ap.add_argument('--out', default=OUT, help='output root (default: neural/rate/)')
    ap.add_argument('--report', action='store_true')
    a = ap.parse_args(argv)
    if a.report:
        N.print_report(N.read_rows(os.path.join(a.out, a.control, a.eval, f'nn_{a.model}.jsonl')))
        return 0
    PG.R.load_published('LPS22HB')
    PP.P = PG.P = PG.R.P
    S.check_swap_record()
    run(a.eval, a.model, a.control, n_seeds=a.seeds, folds=a.folds.split(',') if a.folds else None, updates=a.updates,
        every=a.every, workers=a.workers, keep_cache=a.keep_cache, build_only=a.build_only, out_root=a.out)
    return 0


if __name__ == '__main__':  # pragma: no cover
    sys.exit(main())
