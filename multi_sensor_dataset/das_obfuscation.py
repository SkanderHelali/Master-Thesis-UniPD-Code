#!/usr/bin/env python3
"""
das_obfuscation.py — the obfuscation of Das et al. as a second baseline

Das, Borisov and Caesar (2016, §VI-B, "basic obfuscation") redraw, for each session, a random gain in [0.95, 1.05]
and a random offset, and apply them to the raw readings. Applied literally to an absolute channel the gain alone
moves pressure by kilopascals, so here the gain acts about the channel's training
mean m:

    x' = m + g·(x − m) + o,     g ~ U[0.95, 1.05],     o ~ U[−R, R],     R = scale × |d|,

d the pair's mean offset difference (unit 1 − unit 2; apx_pipeline.offset_constants) and m the channel's mean, both
over the fold's training sessions only. One (g, o) per session, unit and channel, drawn from a hash of (draw,
session, unit, channel), so a session's draw is the same in every fold; scale ∈ {1, 3}; draws 0, 1, 2. No
calibration besides.

* Pressure dataset: calibrated_pipeline's stream (pressure_dataset/revalidation, imported), config `clean`, calibration
  `none`, leave-one-session-out, one fold at a time on chunks obfuscated for that fold.
* Multi-sensor dataset: frozen_eval.setup, then the pipeline's run_task with config `clean` and calibration `none`
  on `primary` and `primary04`, M_PERSIST = [16].
* Control (`--identity`): g = 1, o = 0 must give each pipeline's clean/none rows back.

Reported: per sensor or model and scale, the mean and range over the draws of the per-window effective
accuracy (shape, level, both), the averaging observer, the aligned adversary where the pipeline has it, and the
obfuscation's mean absolute error per channel on the held-out session (`das_mae_<channel>`, against the logged
stream).

Usage:  python das_obfuscation.py pressure SENSOR [--scales 1,3] [--draws 0,1,2] [--identity]
        python das_obfuscation.py multi EVAL MODEL ... [--scales 1,3] [--draws 0,1,2] [--identity]
        python das_obfuscation.py control-pressure SENSOR | control-multi EVAL MODEL
        python das_obfuscation.py summarize
Output: das_obfuscation/pressure/<SENSOR>_s<scale>_d<draw>.jsonl, das_obfuscation/<EVAL>/<MODEL>_s<scale>_d<draw>.jsonl,
        das_obfuscation/das_obfuscation.csv and das_obfuscation_summary.md
"""
import argparse
import json
import os
import sys
import tempfile
import zlib

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
S9 = os.path.normpath(os.path.join(HERE, '..', 'pressure_dataset', 'revalidation'))
sys.path.insert(0, HERE)
sys.path.insert(1, S9)
import frozen_eval as F                      # noqa: E402

PG, PP, S = F.PG, F.PP, F.S
A = PG.A
OUT = os.path.join(HERE, 'das_obfuscation')
SUMMARY = os.path.join(HERE, 'das_obfuscation_summary.md')
GAIN = (0.95, 1.05)
SCALES = [1, 3]
DRAWS = [0, 1, 2]
EVALS = ['primary', 'primary04']
PRESSURE_SENSORS = ['BMP280', 'MS5607', 'LPS22HB']
PRESSURE_RAILS = ['temperature_C', 'pressure_Pa']
M_MULTI = [16]
COLUMNS = ['where', 'unit', 'scale', 'draw', 'fold', 'cell', 'eff', 'coll']
COLLAPSE = 0.05                              # summarize_swap.COLLAPSE
CP = None                                    # calibrated_pipeline, imported on first use (it loads the sweep module)


def calibrated_pipeline():
    global CP
    if CP is None:
        import calibrated_pipeline as cp     # noqa: E402
        CP = cp
    return CP


# The obfuscation
def unit_draw(draw, session, unit, rail):
    """(g, u) of one session, unit and channel: g ~ U[GAIN], u ~ U[−1, 1]; the same in every fold."""
    rng = np.random.RandomState(zlib.crc32(f'{draw}|{session}|{unit}|{rail}'.encode()))
    return float(rng.uniform(*GAIN)), float(rng.uniform(-1.0, 1.0))


def fold_params(chunks, fold, rails):
    """({channel: m}, {channel: |d|}) from the chunks of the fold's training sessions (every label but fold)."""
    train = [c for c in chunks if c['label'] != fold]
    if not train:
        raise ValueError(f'no training chunk for fold {fold}')
    c = A.offset_constants(train, sorted({x['label'] for x in train}), channels=rails)
    m = {r: float(np.mean(np.concatenate([np.asarray(x[r], float) for x in train]))) for r in rails}
    return m, {r: abs(2.0 * c[r][1][0]) for r in rails}


def obfuscate(chunks, rails, m, d, scale, draw, identity=False):
    """Copies of the chunks with x' = m + g·(x − m) + u·scale·|d| per channel."""
    out = []
    for c in chunks:
        c2 = dict(c)
        for r in rails:
            g, u = (1.0, 0.0) if identity else unit_draw(draw, c['label'], int(c['sensor_id']), r)
            c2[r] = m[r] + g * (np.asarray(c[r], float) - m[r]) + u * scale * d[r]
        out.append(c2)
    return out


def held_out_mae(raw, obf, rails, fold):
    """{channel: mean |x' − x|} over the samples of the held-out session."""
    out = {}
    for r in rails:
        a = [np.asarray(x[r], float) for x in raw if x['label'] == fold]
        b = [np.asarray(x[r], float) for x in obf if x['label'] == fold]
        out[r] = float(np.mean(np.abs(np.concatenate(b) - np.concatenate(a)))) if a else float('nan')
    return out


def tag(rows, scale, draw, identity, m, d, mae):
    extra = dict(das_scale=scale, das_draw=draw, das_identity=identity, das_gain=list(GAIN),
                 das_m=json.dumps(m), das_d=json.dumps(d), **{f'das_mae_{r}': v for r, v in mae.items()})
    return [dict(r, **extra) for r in rows]


def write(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write(''.join(json.dumps(r, default=float) + '\n' for r in rows))
    return path


# The two drivers
def run_pressure(sensor, scale, draw, out_root=OUT, identity=False):
    """calibrated_pipeline's clean/none stream, one held-out session at a time, obfuscated for that fold."""
    cp = calibrated_pipeline()
    cp.R.load_published(sensor)
    cp.SENSOR = sensor
    cp.SESSIONS = sorted({ch['label'] for ch in cp.R.P.RAW_CHUNKS})
    cp.START_SAMPLES = int(10 * 60 * cp.FS)
    raw = cp.R.P.RAW_CHUNKS
    clean = [c for c in cp.configs(sensor) if c[0] == 'clean'][0]
    rows = []
    try:
        for fold in cp.SESSIONS:
            m, d = fold_params(raw, fold, PRESSURE_RAILS)
            obf = obfuscate(raw, PRESSURE_RAILS, m, d, scale, draw, identity)
            cp.R.P.RAW_CHUNKS = obf
            rows += tag(cp.run_task((clean, 'none', [fold])), scale, draw, identity, m, d,
                        held_out_mae(raw, obf, PRESSURE_RAILS, fold))
    finally:
        cp.R.P.RAW_CHUNKS = raw
    return write(rows, os.path.join(out_root, 'pressure', f'{sensor}_s{scale}_d{draw}.jsonl'))


_SETUP = {}


def setup_once(eval_, model):
    """frozen_eval.setup, reused while the pipeline module still holds this model's state (main loops model by
    model, then scale and draw)."""
    st = _SETUP.get((eval_, model))
    current = PP.SENSOR if st is not None and st['kind'] == 'pressure' else PG.MODEL
    if st is None or current != model:
        _SETUP.clear()
        st = _SETUP[(eval_, model)] = F.setup(eval_, model)
    return st


def run_multi(eval_, model, scale, draw, out_root=OUT, identity=False):
    """frozen_eval.setup, then the pipeline's run_task with config clean and calibration none on obfuscated chunks."""
    st = setup_once(eval_, model)
    mod = PP if st['kind'] == 'pressure' else PG
    clean = ([c for c in PP.configs(st['pooled']) if c[0] == 'clean'] if st['kind'] == 'pressure'
             else PG.configs(None, ['clean']))[0]
    raw, rails = st['chunks'], st['rails']
    saved = (mod.CHUNKS, mod.M_PERSIST)
    rows = []
    try:
        mod.M_PERSIST = M_MULTI
        for fold in st['test']:
            m, d = fold_params(raw, fold, rails)
            obf = obfuscate(raw, rails, m, d, scale, draw, identity)
            mod.CHUNKS = obf
            rows += tag(mod.run_task((clean, 'none', [fold])), scale, draw, identity, m, d,
                        held_out_mae(raw, obf, rails, fold))
    finally:
        mod.CHUNKS, mod.M_PERSIST = saved
    return write(rows, os.path.join(out_root, eval_, f'{model}_s{scale}_d{draw}.jsonl'))


# The controls
def compare(here, ref):
    ok_rows = here[here.attack.isin(['per_window', 'persist', 'paired_level'])]
    ref = ref[(ref.config == 'clean') & (ref.calib == 'none') & ref.attack.isin(['per_window', 'persist', 'paired_level'])
              & ref.fold.isin(set(ok_rows.fold)) & ref.M.isin(set(ok_rows.M))]
    n, nh, nr, bad = S.compare_rows(ok_rows, ref)
    return n == nh == nr and nh > 0 and not bad, (n, nh, nr, bad)


def control_pressure(sensor, ref_path=None, runner=None):
    """g = 1, o = 0 must reproduce <sensor>_calibrated.jsonl's clean/none rows."""
    with tempfile.TemporaryDirectory() as tmp:
        p = (runner or run_pressure)(sensor, 1, 0, out_root=tmp, identity=True)
        here = pd.read_json(p, lines=True)
    ref = pd.read_json(ref_path or os.path.join(S9, f'{sensor}_calibrated.jsonl'), lines=True)
    return compare(here, ref)


def control_multi(eval_, model, ref_path=None, runner=None):
    """g = 1, o = 0 must reproduce the pooled run's clean/none rows of the evaluation."""
    with tempfile.TemporaryDirectory() as tmp:
        p = (runner or run_multi)(eval_, model, 1, 0, out_root=tmp, identity=True)
        here = pd.read_json(p, lines=True)
    ref = pd.read_json(ref_path or os.path.join(F.POOLED_OUT[eval_], f'prelim_{model}.jsonl'), lines=True)
    return compare(here, ref)


# The reading
def eff(acc):
    return 100.0 * max(acc, 1.0 - acc)


def collapsed(r):
    """summarize_swap.cell's rule: the recall of the side the classifier is on falls below COLLAPSE for one unit."""
    acc, r0, r1 = float(r.acc), float(r.rec0), float(r.rec1)
    recs = (r0, r1) if acc >= 0.5 else (1 - r0, 1 - r1)
    return bool(min(recs) < COLLAPSE)


def read_file(path, where, unit):
    """One row per (fold, cell) of one file: where = 'pressure' or the evaluation, unit = sensor or model."""
    d = pd.read_json(path, lines=True)
    out = []
    for _, r in d.iterrows():
        sk = r.get('skipped')
        if r.attack in ('per_window', 'persist') and not (pd.notna(sk) and bool(sk)):
            cell = f"{r.attack}_{r.featset}" + ('' if r.attack == 'per_window' else f'_M{int(r.M)}')
            out.append(dict(where=where, unit=unit, scale=int(r.das_scale), draw=int(r.das_draw), fold=r.fold,
                            cell=cell, eff=eff(float(r.acc)), coll=collapsed(r)))
        elif r.attack == 'paired_level':
            for k, v in r.items():
                if k.endswith('paired_eff') and pd.notna(v):
                    out.append(dict(where=where, unit=unit, scale=int(r.das_scale), draw=int(r.das_draw),
                                    fold=r.fold, cell=f'aligned_{k[:-len("_paired_eff")]}', eff=100.0 * float(v),
                                    coll=False))
        for k, v in r.items():
            if k.startswith('das_mae_') and r.attack == 'per_window' and r.featset == 'both':
                out.append(dict(where=where, unit=unit, scale=int(r.das_scale), draw=int(r.das_draw), fold=r.fold,
                                cell=f'mae_{k[8:]}', eff=float(v), coll=False))
    return out


def collect(root=OUT):
    rows = []
    for where in ['pressure'] + EVALS:
        d = os.path.join(root, where)
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            if name.endswith('.jsonl'):
                rows += read_file(os.path.join(d, name), where, name.rsplit('_s', 1)[0])
    return pd.DataFrame(rows, columns=COLUMNS)


def summarize(df):
    """Per where, unit, scale and cell: the mean over folds of each draw, then the mean and range over the draws."""
    lines = ['# The obfuscation of Das et al.', '',
             'Effective accuracy (%) or, for mae_*, the mean absolute error on the held-out session; per draw the mean '
             'over the folds, then the mean and the range over the draws.', '',
             '| where | unit | scale | cell | mean | min | max | draws | collapsed |', '|---|---|---|---|---|---|---|---|---|']
    if df.empty:
        return '\n'.join(lines + ['', 'No rows.']) + '\n'
    per_draw = df.groupby(['where', 'unit', 'scale', 'cell', 'draw'], sort=True).agg(
        eff=('eff', 'mean'), coll=('coll', 'any')).reset_index()
    for (w, u, s, c), g in per_draw.groupby(['where', 'unit', 'scale', 'cell'], sort=True):
        lines.append(f'| {w} | {u} | {s} | {c} | {g.eff.mean():.4g} | {g.eff.min():.4g} | {g.eff.max():.4g} | {len(g)} '
                     f'| {int(g.coll.sum())} |')
    return '\n'.join(lines) + '\n'


def main(argv=None, pressure_runner=None, multi_runner=None, controls=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['pressure', 'multi', 'control-pressure', 'control-multi', 'summarize'])
    ap.add_argument('args', nargs='*')
    ap.add_argument('--scales', default=','.join(map(str, SCALES)))
    ap.add_argument('--draws', default=','.join(map(str, DRAWS)))
    ap.add_argument('--identity', action='store_true')
    a = ap.parse_args(argv)
    scales = [int(x) for x in a.scales.split(',')]
    draws = [int(x) for x in a.draws.split(',')]
    if a.cmd == 'summarize':
        df = collect()
        os.makedirs(OUT, exist_ok=True)
        df.to_csv(os.path.join(OUT, 'das_obfuscation.csv'), index=False)
        with open(SUMMARY, 'w') as f:
            f.write(summarize(df))
        print(SUMMARY)
        return 0
    controls = controls or dict(pressure=control_pressure, multi=control_multi)
    if a.cmd in ('pressure', 'control-pressure'):
        if not a.args or any(s not in PRESSURE_SENSORS for s in a.args):
            ap.error(f'SENSOR ∈ {", ".join(PRESSURE_SENSORS)}')
        if a.cmd == 'control-pressure':
            ok, rep = controls['pressure'](a.args[0])
            print(f'control-pressure {a.args[0]}: {rep} -> {"OK" if ok else "FAILED"}', flush=True)
            return 0 if ok else 1
        for sensor in a.args:
            for s in scales:
                for k in draws:
                    print((pressure_runner or run_pressure)(sensor, s, k, identity=a.identity), flush=True)
        return 0
    if len(a.args) < 2 or a.args[0] not in EVALS:
        ap.error(f'EVAL ∈ {", ".join(EVALS)} and at least one MODEL')
    PG.R.load_published('LPS22HB')
    PP.P = PG.P = PG.R.P
    S.check_swap_record()
    if a.cmd == 'control-multi':
        ok, rep = controls['multi'](a.args[0], a.args[1])
        print(f'control-multi {a.args[0]} {a.args[1]}: {rep} -> {"OK" if ok else "FAILED"}', flush=True)
        return 0 if ok else 1
    for model in a.args[1:]:
        for s in scales:
            for k in draws:
                print((multi_runner or run_multi)(a.args[0], model, s, k, identity=a.identity), flush=True)
    return 0


if __name__ == '__main__':  # pragma: no cover
    sys.exit(main())
