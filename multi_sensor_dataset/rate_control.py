#!/usr/bin/env python3
"""
rate_control.py: does the chip-paced models' sample rate reach the shape features?

The six chip-paced models (LIS3DH, ADXL343, MSA311, LIS3MDL, LTR390, ENS160) run on their own oscillators and
the two units of a pair differ in rate by 0.5–5 %. The other evaluations window them in
SAMPLE INDEX (the same N samples on both units, time ignored), on the argument that a chip's per-sample
statistics do not depend on its trim. The residual that argument leaves: a signal at an absolute frequency
(mains, the rig's vibration, the Pi's fan) lands at a different normalised frequency on each unit, so the
spectral shape features (peak frequency, spectral entropy, the wavelet bands) could read the rate after all.
This control asks whether the shape accuracy survives when the rate cannot enter the features.

Per held-out fold, the same defended stream as frozen/<eval>/ (`frozen_eval.setup` / `fold_params` /
`fold_configs`: calibration `train`, QT step frozen on the training data), feature set `shape`, per window;
four streams differ only in a resampling applied to the CALIBRATED stream before the defence, so the defence
sees what a chip sampling at that rate would have produced:

    index         no resampling: the stream as the other evaluations use it. Its row must equal the frozen (clean: the
                  pooled) per-window shape row, or the model is refused — it proves that the detour through
                  `Transformed` + calibration before the pipeline changes nothing;
    common_grid   both units linearly interpolated onto one grid at the pair's mean rate (the rate the window
                  length is set from), each chunk taken as uniformly sampled at its unit's measured rate in that
                  session (`measured_rate_hz`: the chip's own clock over the longest run; the FIFO models'
                  in-burst stamps are nominal, so the measured rate, not the stamps, carries the timing). Train
                  and test on this stream: the rate is gone from both;
    swapped_rate  each unit resampled onto the OTHER unit's rate, so the rate signature changes label; the
                  forest trained on the `index` training windows is tested on it. A fingerprint that is the
                  rate follows it (raw accuracy inverts); one that is the chip's does not;
    interp_only   both units resampled by the same factor as unit 1 takes in common_grid, so the interpolation
                  smoothing of common_grid is applied but the rate gap is kept; train and test on it. It separates
                  "the rate was the fingerprint" from "linear interpolation blurred the fingerprint": a drop under
                  common_grid that interp_only does not show is the rate's;
    interp_test   the `index` forest tested on the interp_only stream: the matched baseline for swapped_rate (the
                  same train/test interpolation shift, the rate gap not swapped), so a drop or inversion that
                  swapped_rate shows beyond interp_test is the swap's, i.e. the rate's.

Linear interpolation at a factor other than 1 sweeps the fractional phase uniformly, so its mean smoothing is the
same for every factor used here: the four resampled streams are matched in that respect. Reading: accuracy
survives common_grid (against interp_only) and swapped_rate does not invert or fall against interp_test → the
shape fingerprint is not the rate; it falls to chance under common_grid with interp_only intact, or inverts
under swapped_rate → it is. Evaluations identity (s01 ↔ s02) and primary (s01 + s02 → s03); configs clean and
hyb_k16.

Usage:  python rate_control.py EVAL [MODEL ...] [--workers N]
Output: rate_control/<EVAL>/prelim_<MODEL>.jsonl (the frozen rows' schema + `control`, `train_stream`, `fs`,
        `rates`), rate_control/<EVAL>/prelim_<MODEL>_meta.json
"""
import os
import sys
import json
import argparse

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import frozen_eval as F                      # noqa: E402
import vote_observer as V                    # noqa: E402

PG, PP, S, A, E = F.PG, F.PP, F.S, F.PG.A, F.E
MODELS = ['LIS3DH', 'ADXL343', 'MSA311', 'LIS3MDL', 'LTR390', 'ENS160']
EVALS = ['identity', 'primary']
CONFIGS = ['clean', 'hyb_k16']
CONTROLS = ['index', 'common_grid', 'interp_only', 'interp_test', 'swapped_rate']
FEATSET, CALIB = 'shape', 'train'
OUT = os.path.join(HERE, 'rate_control')
WORKERS = 3

# set before each pool is forked, inherited by the workers
ST = None
REF = {}
RATES = {}                                   # {session: {unit: Hz}}
TAG = {}


class Transformed:
    """A chunk list seen through a per-chunk transform, one chunk alive at a time. prelim_generic.build_stream
    only enumerates CHUNKS, so it takes this in place of the list."""

    def __init__(self, chunks, tf):
        self.chunks, self.tf = chunks, tf

    def __iter__(self):
        for c in self.chunks:
            yield self.tf(c)

    def __len__(self):
        return len(self.chunks)


def resample(x, r_from, r_to):
    """x, taken as uniformly sampled at r_from Hz, linearly interpolated onto a grid at r_to Hz over the same
    span (the first sample kept, nothing extrapolated)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2 or r_from == r_to:
        return x.copy()
    t = np.arange(n) / r_from
    m = int(np.floor(t[-1] * r_to)) + 1
    return np.interp(np.arange(m) / r_to, t, x)


def target_rate(control, unit, session, rates, fs):
    """The grid rate a unit's chunk is resampled onto under a control; None for the index stream."""
    if control == 'index':
        return None
    if control == 'common_grid':
        return fs
    if control == 'swapped_rate':
        return rates[session][3 - unit]
    if control == 'interp_only':
        return rates[session][unit] * fs / rates[session][1]
    raise ValueError(control)


def transform(chunk, const, rails, rates, control, fs):
    """The chunk calibrated (the defence's constants, as the pipeline applies them) and resampled for a control;
    `ts` follows the new grid from the chunk's first stamp."""
    u = int(chunk['sensor_id'])
    s = chunk['label']
    to = target_rate(control, u, s, rates, fs)
    out = {k: v for k, v in chunk.items() if k not in rails and k != 'ts'}
    for r in rails:
        cal = A.apply_calibration(chunk[r], u, r, const)
        out[r] = cal if to is None else resample(cal, rates[s][u], to)
    if to is None:
        out['ts'] = chunk['ts']
    else:
        n = len(out[rails[0]])
        out['ts'] = int(chunk['ts'][0]) + np.round(np.arange(n) * 1000.0 / to).astype(np.int64)
    return out


def stream(cfg, control, const):
    """prelim_generic.build_stream on the transformed chunks (calibration already applied, so `none`):
    (X shape view, meta, utility)."""
    rails = PG.SPEC['rails']
    old = PG.CHUNKS
    PG.CHUNKS = Transformed(old, lambda c: transform(c, const, rails, RATES, control, PG.SPEC['fs']))
    try:
        X, meta, flats, utility, _ = PG.build_stream(cfg, 'none', None)
    finally:
        PG.CHUNKS = old
    cols = E.views(list(X.columns), [PG.LAYOUT['prefix'][r] for r in rails])[FEATSET]
    return X[cols].values, meta, utility


def split(meta, fold):
    te = (meta.session == fold).values
    return te, ~te


def work(task):
    cfg, fold = task
    name = cfg[0]
    const = PG.constants(CALIB, fold)
    const_info = {r: {u: const[r][u] for u in (1, 2)} for r in PG.SPEC['rails']}
    base = dict(sensor=ST['model'], config=name, wnn=cfg[1], steps=json.dumps(cfg[2]), calib=CALIB,
                task=f'{name}|{CALIB}|{fold}', const=json.dumps(const_info), fold=fold, fs=PG.SPEC['fs'],
                rates=json.dumps(RATES), featset=FEATSET, attack='per_window', M=1, **TAG)
    Xi, mi, ui = stream(cfg, 'index', const)
    y = mi.device.values
    te, tr = split(mi, fold)
    clf = A.rf(PG.P.SEED).fit(Xi[tr], y[tr])
    row = dict(base, control='index', train_stream='index', n_train=int(tr.sum()), n_windows_test=int(te.sum()),
               **ui, **V.score(clf.predict(Xi[te]), y[te]))
    ref = REF.get((name, fold, 'per_window', 1))
    if ref is None or not V.same(row, ref):
        raise V.Mismatch(f"{ST['model']} {name} fold {fold}: index row {row['acc']}/{row['n_test']}/{row['n_correct']} "
                         f"against reference {None if ref is None else (ref['acc'], ref['n_test'], ref['n_correct'])}")
    rows = [dict(row, reproduces=True)]
    for control in ('common_grid', 'interp_only'):
        Xc, mc, uc = stream(cfg, control, const)
        yc = mc.device.values
        tec, trc = split(mc, fold)
        c = A.rf(PG.P.SEED).fit(Xc[trc], yc[trc])
        rows.append(dict(base, control=control, train_stream=control, n_train=int(trc.sum()),
                         n_windows_test=int(tec.sum()), **uc, **V.score(c.predict(Xc[tec]), yc[tec])))
        if control == 'interp_only':
            rows.append(dict(base, control='interp_test', train_stream='index', n_train=int(tr.sum()),
                             n_windows_test=int(tec.sum()), **uc, **V.score(clf.predict(Xc[tec]), yc[tec])))
    Xs, ms, us = stream(cfg, 'swapped_rate', const)
    tes, _ = split(ms, fold)
    rows.append(dict(base, control='swapped_rate', train_stream='index', n_train=int(tr.sum()),
                     n_windows_test=int(tes.sum()), **us, **V.score(clf.predict(Xs[tes]), ms.device.values[tes])))
    print(f"  done {base['task']:36s} " + ' '.join(f"{r['control']} {r['acc']:.4f}" for r in rows), flush=True)
    return rows


def run(eval_, model, workers=None, out_root=OUT):
    global ST, REF, RATES
    st = F.setup(eval_, model)
    st['model'] = model
    ST = st
    RATES = {s: {int(u): float(v) for u, v in r.items()} for s, r in st['meta']['measured_rate_hz'].items()}
    REF = {}
    for n in CONFIGS:
        REF.update(V.reference_rows(eval_, model, n, FEATSET))
    record, tasks = {}, []
    for f in st['test']:
        param, record[f] = F.fold_params(st, f, False)
        tasks += [(c, f) for c in F.fold_configs(st, param, CONFIGS)]
    d = os.path.join(out_root, eval_)
    os.makedirs(d, exist_ok=True)
    out = os.path.join(d, f'prelim_{model}.jsonl')
    done = {json.loads(l)['task'] for l in open(out)} if os.path.exists(out) else set()
    tasks = [t for t in tasks if f'{t[0][0]}|{CALIB}|{t[1]}' not in done]
    meta = dict(st['meta'], rate_control=dict(eval=eval_, configs=CONFIGS, controls=CONTROLS, featset=FEATSET,
                                              calib=CALIB, fs=PG.SPEC['fs'], rates=RATES, sigma_source='train',
                                              ws_source='pooled', folds=record))
    S.write_meta(d, model, meta)
    TAG.clear()
    TAG.update(sigma_source='train', ws_source='pooled', frozen_eval=eval_)
    print(f"{model} [{eval_}]: fs={PG.SPEC['fs']:.3f} rates={RATES} folds {st['test']}; {len(tasks)} tasks "
          f"({len(done)} done)", flush=True)
    V.run_pool(work, tasks, out, workers or WORKERS)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('eval', choices=EVALS)
    ap.add_argument('models', nargs='*', default=MODELS)
    ap.add_argument('--workers', type=int)
    a = ap.parse_args(argv)
    PG.R.load_published('LPS22HB')
    PP.P = PG.P = PG.R.P
    S.check_swap_record()
    for m in a.models:
        run(a.eval, m, a.workers)
    return 0


if __name__ == '__main__':  # pragma: no cover
    sys.exit(main())
