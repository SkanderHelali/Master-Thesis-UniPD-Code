#!/usr/bin/env python3
"""
frozen_eval.py: the defences with their QT step frozen on the training data

The pooled runs (prelim_generic / prelim_pressure within s01, cross_session across sessions, swap_eval around
the swap) set the QT step from the noise floor σ pooled over ALL the data under evaluation, the held-out part
included. Here the step of every σ-dependent config is set, per held-out fold, from that fold's TRAINING data
only, with the loaders' own formula, and the defended stream is evaluated on the held-out fold as before. One
variable moves:

* σ_f = mean over the two units of the std noise floor (campaign_data.noise_floor) on the chunks whose
  label is not f (the calibration segment is not part of them), with the loaders' zero fallback; pressure
  Δ_P,f = round(the same mean on pressure_Pa, 3). Δ_T stays the fixed physical step it always was.
* the value lattice (calibration constants are rounded to it) stays the pooled one; the training-only lattice
  is recomputed per fold and must agree, or the model is refused (then clean/wnn rows would move too).
* the window length stays the pooled one (`ws_source: pooled`): it is the adversary's choice, not the
  defence's, and it moves by 0–4 samples in ≈ 5,000 between s01-only and pooled rates.
  Keeping it keeps the clean/wnn rows shared, so they are not rerun.
* configs: the σ-dependent configs of each pooled run (every config but clean and wnn), the calibrations it
  had; one task per held-out fold. The pooled `none` / `calibseg` tasks covered all folds at once; their
  stream and each fold's training set do not depend on the fold set (the persistent observer's RNG is drawn
  inside the fold loop), so the split by itself changes no row: `--self-check` proves it.
* evaluations: `within` (s01 to its cutoff, four blocks, leave-one-block-out), `identity`
  (s01 ↔ s02, the cross-session evaluation), `primary` (s01 + s02 → s03), `reverse` (s03 → s01 + s02), and
  swap_eval's s04 modes: `primary04` (s01 + s02 → s04 without its hot hours), `primary04_all`
  (every hour), `postx` (s03 ↔ s04). primary04's frozen step is primary's: same training sessions.
* `mae_sigma_*` (generic) is divided by the σ the step used, so it differs between pooled and frozen rows;
  compare utility in physical units (`mae_<rail>`, pressure `temp_mae` / `press_mae`).

A "factory" step fixed once, from the calibration segment, for every evaluation is not run.

Usage:  python frozen_eval.py EVAL [MODEL ...] [--workers 12] [--configs a,b] [--calibs train,...]
        python frozen_eval.py EVAL MODEL ... --self-check [--configs ...] [--calibs ...]
        EVAL ∈ within, identity, primary, reverse, primary04, primary04_all, postx, cross, cross_b
Output: frozen/<EVAL>/prelim_<MODEL>.jsonl (the pooled rows' schema + sigma_source, ws_source) and
        frozen/<EVAL>/prelim_<MODEL>_meta.json (the loader's meta + `frozen`: σ per fold, the lattice check)
"""
import os
import sys
import json
import argparse
import tempfile

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import campaign_eval as E                    # noqa: E402
import campaign_data as C                    # noqa: E402
import cross_session as X                    # noqa: E402
import prelim_pressure as PP                 # noqa: E402
import prelim_generic as PG                  # noqa: E402
import swap_eval as S                        # noqa: E402

FROZEN_OUT = os.path.join(HERE, 'frozen')
S04_EVALS = ['primary04', 'primary04_all', 'postx']
CROSS_EVALS = ['cross', 'cross_b']           # one session from each side of the swap per fold
EVALS = ['within', 'identity', 'primary', 'reverse'] + S04_EVALS + CROSS_EVALS
POOLED_OUT = {'within': HERE, 'identity': X.XOUT,
              **{e: os.path.join(S.SWAP_OUT, e) for e in ['primary', 'reverse'] + S04_EVALS + CROSS_EVALS}}
UNTIL_MS = int(pd.Timestamp(X.CUTOFF_22OCT).value // 10 ** 6)
SIGMA_FREE = ('clean', 'wnn')                # the configs whose stream does not use σ
LATTICE_RTOL = 1e-9
RESUME_KEYS = ('n_chunks', 'n_calib_chunks', 'noise_floor', 'frozen')

TAG = {}                                     # set before each pool is forked: added to every row
RUNNER = None


# Frozen parameters
def sigma_of(chunks, rails):
    """The loaders' σ per rail (cross_session.xload_generic, prelim_generic.load): the mean over the two
    units of the std noise floor; a channel that never moves within a chunk falls back to its smallest
    nonzero step; 0 → None."""
    out = {}
    for r in rails:
        s = float(np.mean([C.noise_floor(chunks, r, u)[0] for u in (1, 2)]))
        if s == 0:
            d = np.concatenate([np.abs(np.diff(c[r])) for c in chunks])
            s = float(d[d > 0].min()) if (d > 0).any() else 0.0
        out[r] = s or None
    return out


def dp_of(chunks):
    """The pressure loaders' Δ_P (prelim_pressure.load, cross_session.xload_pressure)."""
    return round(float(np.mean([C.noise_floor(chunks, 'pressure_Pa', u)[0] for u in (1, 2)])), 3)


def training(chunks, fold):
    """The chunks a fold's classifier trains on: every label but the fold (calibration chunks are separate)."""
    return [c for c in chunks if c['label'] != fold]


def same_lattice(a, b, rtol=LATTICE_RTOL):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= rtol * max(abs(a), abs(b))


def lattice_check(chunks, cal_chunks, rails, pooled, fold):
    """(training-only lattice per rail, the rails where it disagrees with the pooled one)."""
    got = {r: PG.lattice_step(training(chunks, fold) + cal_chunks, r) for r in rails}
    return got, [r for r in rails if not same_lattice(got[r], pooled[r])]


def ratio(a, b):
    return None if a is None or b is None or not b else a / b


# Loading: the module state of one evaluation
def setup(eval_, model):
    """Load one model for one evaluation and set the pipeline module's state as its own driver does.
    Returns dict(kind, chunks, cal_chunks, test, rails, pooled, meta)."""
    if model in S.PRESSURE:
        if eval_ == 'within':
            chunks, cal, labels, dp, meta = PP.load(model, 4, PP.GUARD_MS, UNTIL_MS)
            test = labels
        else:
            md = S.configure(eval_)
            chunks, cal, labels, dp, meta = S.load_pressure(model, md)
            test = md['test']
        PP.SENSOR, PP.CHUNKS, PP.CALIB_CHUNKS, PP.BLOCKS, PP.DP_FLOOR = model, chunks, cal, labels, dp
        return dict(kind='pressure', chunks=chunks, cal_chunks=cal, test=list(test), rails=list(PP.RAILS),
                    pooled=dp, meta=meta)
    if eval_ == 'within':
        chunks, cal, labels, sigma, meta, spec = PG.load(model, PG.MODELS[model], 4, PG.GUARD_MS, UNTIL_MS)
        test = labels
    else:
        md = S.configure(eval_)
        chunks, cal, labels, sigma, meta, spec = S.load_generic(model, md)
        test = md['test']
    PG.CHUNKS, PG.CALIB_CHUNKS, PG.BLOCKS, PG.SIGMA = chunks, cal, labels, sigma
    PG.MODEL, PG.SPEC = model, spec
    PG.RES = {r: PG.lattice_step(chunks + cal, r) for r in spec['rails']}
    PG.WS = E.window_length(spec['fs']); PG.SS = PG.WS // 2
    PG.FEAT = E.bind_features(PG.P, PG.WS, spec['fs'])
    PG.LAYOUT = E.layout(spec['rails'])
    meta.update(ws=PG.WS, ss=PG.SS, control_press_step=None, lattice=PG.RES)
    return dict(kind='generic', chunks=chunks, cal_chunks=cal, test=list(test), rails=list(spec['rails']),
                pooled=sigma, meta=meta)


def pooled_grid(eval_, model):
    """(σ-dependent config names, calibrations) of the pooled run, in first-seen order."""
    rows = [json.loads(l) for l in open(os.path.join(POOLED_OUT[eval_], f'prelim_{model}.jsonl'))]
    cfgs = list(dict.fromkeys(r['config'] for r in rows if r['config'] not in SIGMA_FREE))
    return cfgs, list(dict.fromkeys(r['calib'] for r in rows))


def fold_params(st, fold, pooled_sigma):
    """The frozen parameters of one held-out fold, and the record for the meta."""
    tr = training(st['chunks'], fold)
    if st['kind'] == 'pressure':
        p = st['pooled'] if pooled_sigma else dp_of(tr)
        return p, dict(press_step=p, pooled_press_step=st['pooled'], ratio=ratio(p, st['pooled']),
                       n_train_chunks=len(tr))
    p = dict(st['pooled']) if pooled_sigma else sigma_of(tr, st['rails'])
    lat, bad = lattice_check(st['chunks'], st['cal_chunks'], st['rails'], PG.RES, fold)
    if bad:
        raise SystemExit(f"{PG.MODEL} fold {fold}: training-only lattice {[(r, lat[r], PG.RES[r]) for r in bad]} "
                         'differs from the pooled one; clean/wnn rows would move too. Refused.')
    return p, dict(sigma=p, pooled_sigma=dict(st['pooled']),
                   ratio={r: ratio(p[r], st['pooled'][r]) for r in st['rails']}, lattice_train=lat,
                   n_train_chunks=len(tr))


def fold_configs(st, param, names):
    if st['kind'] == 'pressure':
        return [c for c in PP.configs(param) if c[0] in names]
    PG.SIGMA = param
    return PG.configs(None, names)


# Running
def run_tagged(task):
    """The pipeline's run_task, its rows tagged with the frozen run's record (TAG, set before the fork)."""
    return [dict(r, **TAG) for r in RUNNER(task)]


def run_eval(eval_, model, out_dir, workers=12, names=None, calibs=None, pooled_sigma=False):
    """Run the σ-dependent configs of one model and evaluation, one pool per held-out fold. Returns the jsonl."""
    global RUNNER
    st = setup(eval_, model)
    g_names, g_calibs = pooled_grid(eval_, model)
    names = [n for n in g_names if names is None or n in names]
    calibs = [c for c in g_calibs if calibs is None or c in calibs]
    params, record = {}, {}
    for f in st['test']:
        params[f], record[f] = fold_params(st, f, pooled_sigma)
    # configs and calibrations stay out of the meta: a later job adds configs to the same file, and the
    # resume check compares this block; the rows say what ran.
    meta = dict(st['meta'], frozen=dict(eval=eval_, sigma_source='pooled' if pooled_sigma else 'train',
                                        ws_source='pooled', lattice_source='pooled', folds=record))
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f'prelim_{model}.jsonl')
    meta_path = os.path.join(out_dir, f'prelim_{model}_meta.json')
    n_done = sum(1 for _ in open(out)) if os.path.exists(out) else 0
    PP.check_resume(meta_path, meta, n_done, RESUME_KEYS)
    S.write_meta(out_dir, model, meta)
    RUNNER = PP.run_task if st['kind'] == 'pressure' else PG.run_task
    for f in st['test']:
        cfgs = fold_configs(st, params[f], names)
        tasks, done = S.pending([(c, cal, [f]) for c in cfgs for cal in calibs], out)
        TAG.clear()
        TAG.update(sigma_source=meta['frozen']['sigma_source'], ws_source='pooled', frozen_eval=eval_)
        print(f"{model} [{eval_}] fold {f}: {record[f]}; {len(tasks)} tasks ({done} done)", flush=True)
        S.run_pool(run_tagged, tasks, out, workers)
    return out


def self_check(eval_, model, names, calibs, workers):
    """The frozen runner with the POOLED σ must reproduce the pooled rows of this evaluation."""
    ref = pd.read_json(os.path.join(POOLED_OUT[eval_], f'prelim_{model}.jsonl'), lines=True)
    with tempfile.TemporaryDirectory() as tmp:
        here = pd.read_json(run_eval(eval_, model, tmp, workers, names, calibs, pooled_sigma=True), lines=True)
    n, nh, nr, bad = S.compare_rows(here, ref)
    ok = n == nh == nr and nh > 0 and not bad
    print(f"self-check {eval_} {model}: {n} rows matched of {nh} here / {nr} pooled on these configs; "
          f"mismatches: {bad or 'none'} -> {'OK' if ok else 'FAILED'}", flush=True)
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('eval', choices=EVALS)
    ap.add_argument('models', nargs='*')
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--configs', help='comma list (default: every σ-dependent config of the pooled run)')
    ap.add_argument('--calibs', help='comma list (default: the pooled run\'s)')
    ap.add_argument('--self-check', action='store_true')
    a = ap.parse_args(argv)
    PG.R.load_published('LPS22HB')
    PP.P = PG.P = PG.R.P
    names = a.configs.split(',') if a.configs else None
    calibs = a.calibs.split(',') if a.calibs else None
    models = a.models or sorted(os.path.basename(p)[7:-6] for p in os.listdir(POOLED_OUT[a.eval])
                                if p.startswith('prelim_') and p.endswith('.jsonl') and p[7:-6] in
                                set(S.PRESSURE) | set(PG.MODELS))
    if a.self_check:
        return 0 if all([self_check(a.eval, m, names, calibs, a.workers) for m in models]) else 1
    if a.eval != 'within':
        S.check_swap_record()
    for m in models:
        run_eval(a.eval, m, os.path.join(FROZEN_OUT, a.eval), a.workers, names, calibs)
    return 0


if __name__ == '__main__':  # pragma: no cover
    sys.exit(main())
