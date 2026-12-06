#!/usr/bin/env python3
"""
prelim_generic.py — a first look at the models of the multi-sensor dataset on session s01
Preliminary, with the same three limits as `prelim_pressure.py`: one session (leave-one-BLOCK-out
inside s01 with guard bands, not leave-session-out), no position swap in the data ("unit OR slot"), one
RF seed. On top of those, the defence and the windows are a first choice for these modalities:

* the HOST-PACED models (read at a fixed rate the logger sets, both units on one grid: MLX90393,
  TMAG5273, VL53L0X, APDS9960, VCNL4040, VEML7700, TSL2591, SGP40, AGS02MA) are windowed in time;
* the CHIP-PACED models (LIS3DH, ADXL343, MSA311, LIS3MDL, LTR390, ENS160) run on their own
  oscillators and the two units differ in rate. They are evaluated in the INDEX
  domain: windows of the same N samples on both units, time ignored, N = 51.2 s at the pair's
  mean measured rate. Under the null "identical chips, different oscillator trim" the per-sample
  statistics are the same in that domain (assuming each chip's digital filter scales with its
  ODR); the rate itself is a separate fingerprint, measured by `prelim_rate.py` and left out of
  these numbers. Residual: signals at
  absolute frequencies land at slightly different normalised frequencies, and a window spans up
  to 5 % more time on the slower unit. The FIFO models (LIS3DH, ADXL343) stamp samples inside a
  burst at the nominal 10 ms, so a time-domain resampling would rest on reconstructed times. The
  accelerometers add |a| and the LIS3MDL |B| as channels (orientation is mounting);
  loaded part by part (`campaign_data.model_frames`), MSA311 `repeat` samples dropped, FIFO and
  LIS3MDL overruns counted; the aligned-stream comparison pairs windows overlapping by ≥ half;
* window = max(256 samples, 51.2 s), stride half a window (`campaign_eval.window_length`);
* every channel of a model is one feature block: the sweeps' extractor (`win_feats_opt`) re-bound to the window
  and rate (`campaign_eval.bind_features`) on the guarded-demeaned window, plus level features;
* the defence is the pressure one per channel (offset calibration → WNN db4 level 4 → QT) with the
  QT step at k × that channel's empirical noise floor (σ of first differences / √2), k ∈ K_GRID;
  `wnn` is WNN alone, `qt_k4` QT alone;
* data rules from the bring-up: VL53L0X keeps range_status 11 with range > 0; AGS02MA drops
  the resistance of a cycle flagged `after_error`; SGP40 drops its 0 after a configure;
* calibration constants are rounded to the channel's native resolution (its value lattice, found
  from the data) — what a device subtracting from an integer register does. Without it a
  non-integer constant gives every value of unit 1 one fractional part and every value of unit 2
  another (VL53L0X .504 / .496 mm after a ±1.504 mm correction), and the level features read the
  unit from it: for VL53L0X it takes the calibrated level adversary from 83 to 99.6 %.
  Any QT step puts both units back on one lattice, so only the unquantised configs carried it.
  The control path (`--control`) keeps the pressure script's unrounded constants.

Control: `--control` runs BMP280 through this path with the pressure layout and the steps of
`prelim_pressure.py` (hyb_0.25 at its Δ_P floor, and clean); its rows must equal that script's
for the same task, fold, adversary and featset, which is checked at the end of the control run.

Usage:  python prelim_generic.py [MODEL ...] [--workers 14] [--blocks 4] [--guard-min 30]
                                 [--until 2026-10-22T09:03:35.505Z] [--configs clean,wnn,...]
                                 [--calibs none,train]
        python prelim_generic.py --control --until 2026-10-22T09:03:35.600Z   (the pressure runs' data)
Output: prelim_<MODEL>.jsonl + prelim_<MODEL>_meta.json  (control: prelim_control_BMP280.*)
"""
import os
import sys
import json
import time
import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(OUT_DIR)
sys.path.insert(0, OUT_DIR)
sys.path.insert(0, os.path.join(REPO_DIR, 'pressure_dataset', 'revalidation'))
import campaign_data as C                    # noqa: E402
import campaign_eval as E                    # noqa: E402
import apx_pipeline as A                     # noqa: E402
import revalidate_sweeps_multiseed as R      # noqa: E402

RAW = os.path.join(OUT_DIR, 'raw')
SESSION, CALIB = 's01', 'calib_20261019b'
MAG = ['mag_x_uT', 'mag_y_uT', 'mag_z_uT', 'temperature_C']
MODELS = {
    'MLX90393': dict(fs=20.0, rails=MAG),
    'TMAG5273': dict(fs=80.0, rails=MAG, parts=True),      # host-paced, but ≈ 150 M rows: read part by part
    'VL53L0X': dict(fs=5.0, rails=['range_mm']),
    'APDS9960': dict(fs=5.0, rails=['prox_counts', 'clear_counts', 'red_counts', 'green_counts', 'blue_counts']),
    'VCNL4040': dict(fs=5.0, rails=['prox_counts']),          # ALS not configured: no rail
    'VEML7700': dict(fs=2.0, rails=['als_counts', 'white_counts']),
    'TSL2591': dict(fs=2.0, rails=['full_counts', 'ir_counts']),
    'SGP40': dict(fs=1.0, rails=['sraw_ticks']),
    'AGS02MA': dict(fs=0.5, rails=['resistance_ohm']),
}
ACC = ['accel_x_g', 'accel_y_g', 'accel_z_g']
MAG3 = ['mag_x_uT', 'mag_y_uT', 'mag_z_uT']
CHIP = {
    'LIS3DH': dict(rails=ACC, derived={'accel_mag_g': ACC}, flags=('fifo_overrun',)),
    'ADXL343': dict(rails=ACC, derived={'accel_mag_g': ACC}, flags=('fifo_overrun',)),
    'MSA311': dict(rails=ACC, derived={'accel_mag_g': ACC}, drop=('repeat',)),
    'LIS3MDL': dict(rails=MAG3 + ['temperature_C'], derived={'mag_B_uT': MAG3}, flags=('overrun',)),
    'LTR390': dict(rails=['als_counts']),                                     # lux is derived
    'ENS160': dict(rails=['resistance_hp0_ohm', 'resistance_hp2_ohm', 'resistance_hp3_ohm']),   # hp1 is constant
}
MODELS.update({m: dict(s, paced='chip', fs=None) for m, s in CHIP.items()})
CONTROL = dict(fs=5.0, rails=['temperature_C', 'pressure_Pa'])
K_GRID = [1, 4, 16, 64]
M_PERSIST = [16, 64, 128]
PERSIST_FEATSETS = ['shape', 'both']
GUARD_MS = 30 * 60 * 1000
CALIB_SKIP_MS = 30 * 60 * 1000

# set in main(), inherited by the forked workers
MODEL = SPEC = CHUNKS = CALIB_CHUNKS = BLOCKS = SIGMA = LAYOUT = FEAT = RES = None
WS = SS = None
P = None


# Data
def load_frames(session_dir, model, rails, spec=None, until_ms=None):
    """Per-unit sample frames after the bring-up data rules (chip-paced models part by part, with
    their derived magnitude channels), the samples dropped for a missing rail, by a data rule, and
    the flag counts."""
    spec = spec or {}
    if spec.get('paced') == 'chip' or spec.get('parts'):
        frames, dropped, counts = C.model_frames(session_dir, model, rails, until_ms=until_ms,
                                                 flags=spec.get('flags', ()), drop=spec.get('drop', ()))
        for name, comps in spec.get('derived', {}).items():
            for f in frames.values():
                f[name] = np.sqrt(sum(f[c].to_numpy() ** 2 for c in comps))
        rule = {u: sum(counts.get(f, {}).get(u, 0) for f in spec.get('drop', ())) for u in frames}
        return frames, dropped, rule, counts
    extra = {'VL53L0X': ['range_status']}.get(model, [])
    rows = C.read_model(session_dir, model, rails + extra)
    if until_ms is not None:
        rows = rows[rows['ts'] < until_ms]
    if model == 'AGS02MA':
        flags = C.read_model(session_dir, model, ['after_error'], events=('burst',))
        key = ['label', 'run', 'mcu_millis']
        bad = set(map(tuple, flags[key].astype(str).values))
        rows = rows[~rows[key].astype(str).apply(tuple, axis=1).isin(bad)] if len(bad) else rows
    frames, dropped = C.unit_frames(rows, rails + extra)
    rule_dropped = {}
    for u, f in frames.items():
        keep = np.ones(len(f), bool)
        if model == 'VL53L0X':
            keep = (f['range_status'] == 11).to_numpy() & (f['range_mm'] > 0).to_numpy()
        if model == 'SGP40':
            keep = (f['sraw_ticks'] != 0).to_numpy()
        rule_dropped[u] = int((~keep).sum())
        frames[u] = f[keep].drop(columns=extra).reset_index(drop=True)
    return frames, dropped, rule_dropped, {}


def step_for(sigma, k):
    return None if sigma is None else round(float(k * sigma), 6)


def configs(control_dp=None, only=None):
    if control_dp is not None:
        return [('clean', False, None), ('hyb_0.25', True, {'temperature_C': 0.25, 'pressure_Pa': control_dp})]
    c = [('clean', False, None), ('wnn', True, None),
         ('qt_k4', False, {r: step_for(SIGMA[r], 4) for r in SPEC['rails']})]
    c += [(f'hyb_k{k}', True, {r: step_for(SIGMA[r], k) for r in SPEC['rails']}) for k in K_GRID]
    return [x for x in c if only is None or x[0] in only]


def lattice_step(chunks, rail, tol=1e-3):
    """The channel's resolution if every value sits on one lattice x0 + k·res (both units), else None."""
    vals = np.concatenate([c[rail] for c in chunks])
    d = np.diff(np.unique(vals[::max(1, len(vals) // 5_000_000)]))   # the resolution from a subsample
    if not len(d):
        return None
    res = float(d.min())
    k = (vals - vals[0]) / res
    return res if float(np.max(np.abs(k - np.round(k)))) < tol else None


def constants(calib, fold):
    if calib == 'none':
        return None
    if calib == 'calibseg':
        c = A.offset_constants(CALIB_CHUNKS, ['calib'], channels=SPEC['rails'])
    else:
        c = A.offset_constants(CHUNKS, [b for b in BLOCKS if b != fold], channels=SPEC['rails'])
    for r in SPEC['rails']:
        if RES and RES.get(r):
            for u in (1, 2):
                a, b = c[r][u]
                c[r][u] = (round(a / RES[r]) * RES[r], b)
    return c


# One task
def build_stream(cfg, calib, fold):
    name, wnn, steps = cfg
    rails = SPEC['rails']
    const = constants(calib, fold)
    feats, meta, flats = [], [], []
    tot = 0
    sae = {r: 0.0 for r in rails}
    for ci, ch in enumerate(CHUNKS):
        u = int(ch['sensor_id'])
        cal = {r: A.apply_calibration(ch[r], u, r, const) for r in rails}
        dfd = {r: A.wnn_qt(cal[r], None if steps is None else steps[r], P.wavelet_notch_naive, wnn=wnn) for r in rails}
        tot += len(ch['ts'])
        for r in rails:
            sae[r] += float(np.sum(np.abs(dfd[r] - cal[r])))
        for j, i in enumerate(A.window_starts(len(ch['ts']), WS, SS)):
            win = {r: dfd[r][i:i + WS] for r in rails}
            feats.append(E.window_features_multi(win, FEAT, A.guarded_demean, A.level_features, **LAYOUT))
            meta.append((ci, u - 1, ch['label'], j, int(ch['ts'][i])))
            flats.append([bool(np.ptp(win[r]) == 0) for r in rails])
    X = pd.DataFrame(feats).fillna(0)
    meta = pd.DataFrame(meta, columns=['chunk', 'device', 'session', 'idx', 't0'])
    flats = pd.DataFrame(flats, columns=rails)
    utility = {f'mae_{r}': sae[r] / tot for r in rails}
    utility.update({f'mae_sigma_{r}': (sae[r] / tot) / SIGMA[r] if SIGMA[r] else None for r in rails})
    const_info = None if const is None else {r: {u: const[r][u] for u in (1, 2)} for r in rails}
    return X, meta, flats, utility, const_info


def flat_fractions(meta, flats, mask):
    return {f'flat_{LAYOUT["prefix"][r]}_u{d + 1}': float(flats.loc[mask & (meta.device == d).values, r].mean())
            if (mask & (meta.device == d).values).any() else None for r in SPEC['rails'] for d in (0, 1)}


def run_task(args):
    cfg, calib, folds = args
    t0 = time.time()
    name, wnn, steps = cfg
    X, meta, flats, utility, const_info = build_stream(cfg, calib, folds[0] if calib == 'train' else None)
    prefixes = [LAYOUT['prefix'][r] for r in SPEC['rails']]
    Xv = {k: X[v].values for k, v in E.views(list(X.columns), prefixes).items()}
    allm = np.ones(len(meta), bool)
    base = dict(sensor=MODEL, config=name, wnn=wnn, steps=json.dumps(steps), calib=calib,
                task=f'{name}|{calib}|{"+".join(folds)}', const=json.dumps(const_info), ws=WS, ss=SS,
                **utility, **flat_fractions(meta, flats, allm))
    if steps is not None and set(steps) == {'temperature_C', 'pressure_Pa'}:
        base.update(temp_step=steps['temperature_C'], press_step=steps['pressure_Pa'])
    rows = []
    y = meta.device.values
    for fold in folds:
        te = (meta.session == fold).values; tr = ~te
        if te.sum() == 0 or len(np.unique(y[te])) < 2:
            continue
        fb = dict(base, fold=fold, n_train=int(tr.sum()), n_windows_test=int(te.sum()),
                  **{f'test_{k}': v for k, v in flat_fractions(meta, flats, te).items()})
        for fs, Xf in Xv.items():
            r = A.fit_eval(Xf[tr], y[tr], Xf[te], y[te], P.SEED)
            rows.append(dict(fb, featset=fs, attack='per_window', M=1, **r))
        for fs in PERSIST_FEATSETS:
            for M in M_PERSIST:
                rng = np.random.RandomState(P.SEED + 101 * M + sum(map(ord, name)) + len(calib))
                Xg, yg, gg = A.random_group_average(Xv[fs], meta, M, rng)
                teg = gg == fold; trg = ~teg
                if teg.sum() < 10 or len(np.unique(yg[teg])) < 2 or len(np.unique(yg[trg])) < 2:
                    rows.append(dict(fb, featset=fs, attack='persist', M=M, skipped=True,
                                     n_groups_test=int(teg.sum())))
                    continue
                r = A.fit_eval(Xg[trg], yg[trg], Xg[teg], yg[teg], P.SEED)
                rows.append(dict(fb, featset=fs, attack='persist', M=M, n_train=int(trg.sum()), **r))
        m1 = meta[(meta.session == fold) & (meta.device == 0)].sort_values('t0')
        m2 = meta[(meta.session == fold) & (meta.device == 1)].sort_values('t0')
        tol = 1000.0 * SS / SPEC['fs'] / 2 if SPEC.get('paced') == 'chip' else max(1000.0, 2000.0 / SPEC['fs'])
        i, j = C.align_nearest(m1.t0.values, m2.t0.values, tol)
        a, b = m1.index.values[i], m2.index.values[j]
        paired = {}
        for r in SPEC['rails']:
            pre = LAYOUT['prefix'][r]
            d = A.paired_level_diagnostic(X.loc[a, f'{pre}L_mean'].values, X.loc[b, f'{pre}L_mean'].values)
            paired.update({f'{pre}_{k}': v for k, v in d.items()})
        rows.append(dict(fb, featset='level', attack='paired_level', M=1,
                         n_unpaired=int(len(m1) + len(m2) - 2 * len(i)), **paired))
    print(f"  done {base['task']:44s} {len(rows):3d} rows  {time.time() - t0:5.0f}s", flush=True)
    return rows


# Driver
def measured_rates(frames):
    """Each unit's rate from the monotonic clock over its longest run (the chip's own clock)."""
    out = {}
    for u, f in frames.items():
        best = max(f.groupby('run').mcu_millis.agg(['size', 'min', 'max']).itertuples(), key=lambda r: r.size)
        out[u] = (best.size - 1) / ((best.max - best.min) / 1e9)
    return out


def load(model, spec, n_blocks, guard_ms, until_ms=None):
    """Chunks of s01 and of the calibration segment, the noise floors and offsets. Returns the
    spec as evaluated: for a chip-paced model `rails` gains the derived channels and `fs` is the
    pair's mean measured rate."""
    raw_rails = spec['rails']
    chip = spec.get('paced') == 'chip'
    frames, dropped, rule_dropped, flag_counts = load_frames(os.path.join(RAW, SESSION), model, raw_rails, spec, until_ms)
    inv = C.inventory(frames)
    rates = measured_rates(frames)
    if chip:
        spec = dict(spec, rails=raw_rails + list(spec.get('derived', {})), fs=float(np.mean(list(rates.values()))))
    else:
        for u, v in inv.items():
            assert abs(v['median_step_ms'] - 1000.0 / spec['fs']) <= 1.0, f'{model}-{u} is not at {spec["fs"]} Hz: {v}'
    rails = spec['rails']
    t_start = min(f.ts.iloc[0] for f in frames.values()); t_end = max(f.ts.iloc[-1] for f in frames.values()) + 1
    blocks = C.make_blocks(t_start, t_end, n_blocks, guard_ms)
    chunks = C.to_chunks(frames, rails, SESSION, blocks=blocks)
    cal_chunks, cal_meta = [], None
    if os.path.isdir(os.path.join(RAW, CALIB)):
        cf, cd, crd, _ = load_frames(os.path.join(RAW, CALIB), model, raw_rails, spec)
        if len(cf) == 2:
            cal_chunks = C.to_chunks(cf, rails, 'calib', skip_ms=CALIB_SKIP_MS)
            cal_meta = dict(inventory=C.inventory(cf), dropped_partial=cd, dropped_rules=crd)
    sigma = {}
    floors = {}
    for r in rails:
        fl = {u: C.noise_floor(chunks, r, u) for u in (1, 2)}
        floors[r] = {u: dict(std=v[0], robust=v[1]) for u, v in fl.items()}
        s = float(np.mean([fl[u][0] for u in (1, 2)]))
        if s == 0:   # a channel that never moves within a chunk: quantise at its resolution, if any
            d = np.concatenate([np.abs(np.diff(c[r])) for c in chunks])
            s = float(d[d > 0].min()) if (d > 0).any() else 0.0
        sigma[r] = s or None
    offs = {}
    groups = [(b[0], [c for c in chunks if c['label'] == b[0]]) for b in blocks] + \
             ([('calib', cal_chunks)] if cal_chunks else [])
    for lab, chs in groups:
        m = {u: {r: float(np.concatenate([c[r] for c in chs if c['sensor_id'] == u]).mean()) for r in rails}
             for u in (1, 2)}
        offs[lab] = {r: m[1][r] - m[2][r] for r in rails}
    del frames
    meta = dict(model=model, session=SESSION, fs=spec['fs'], paced=spec.get('paced', 'host'), rails=rails,
                inventory=inv, measured_rate_hz=rates, until_ms=until_ms, flag_counts=flag_counts,
                dropped_partial=dropped, dropped_rules=rule_dropped, calib=cal_meta,
                blocks=[dict(name=n, start_ms=a, end_ms=b, hours=(b - a) / 3.6e6) for n, a, b in blocks],
                guard_ms=guard_ms, calib_skip_ms=CALIB_SKIP_MS, n_chunks=len(chunks), n_calib_chunks=len(cal_chunks),
                noise_floor=floors, sigma=sigma, k_grid=K_GRID, offsets_u1_minus_u2=offs)
    return chunks, cal_chunks, [b[0] for b in blocks], sigma, meta, spec


def run_model(model, spec, args, control=False):
    global MODEL, SPEC, CHUNKS, CALIB_CHUNKS, BLOCKS, SIGMA, LAYOUT, FEAT, WS, SS, RES
    until_ms = int(pd.Timestamp(args.until).value // 10 ** 6) if args.until else None
    CHUNKS, CALIB_CHUNKS, BLOCKS, SIGMA, meta, spec = load(model, spec, args.blocks, int(args.guard_min * 60000), until_ms)
    MODEL, SPEC = model, spec
    RES = None if control else {r: lattice_step(CHUNKS + CALIB_CHUNKS, r) for r in spec['rails']}
    WS = E.window_length(spec['fs']); SS = WS // 2
    FEAT = E.bind_features(P, WS, spec['fs'])
    LAYOUT = E.PRESSURE_LAYOUT if control else E.layout(spec['rails'])
    control_dp = round(float(np.mean([meta['noise_floor']['pressure_Pa'][u]['std'] for u in (1, 2)])), 3) \
        if control else None
    meta.update(ws=WS, ss=SS, control_press_step=control_dp, lattice=RES)
    tag = f'control_{model}' if control else model
    with open(os.path.join(OUT_DIR, f'prelim_{tag}_meta.json'), 'w') as f:
        json.dump(meta, f, indent=1, default=str)
    calibs = ['none', 'train'] if control else (['none', 'calibseg', 'train'] if CALIB_CHUNKS else ['none', 'train'])
    if args.calibs and not control:
        calibs = [c for c in calibs if c in args.calibs.split(',')]
    tasks = []
    for cfg in configs(control_dp, args.configs.split(',') if args.configs and not control else None):
        for calib in calibs:
            tasks += [(cfg, calib, [b]) for b in BLOCKS] if calib == 'train' else [(cfg, calib, BLOCKS)]
    out_path = os.path.join(OUT_DIR, f'prelim_{tag}.jsonl')
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path):
            done.add(json.loads(line)['task'])
    tasks = [t for t in tasks if f'{t[0][0]}|{t[1]}|{"+".join(t[2])}' not in done]
    print(f"{tag}: fs={spec['fs']:.3f} WS={WS} SS={SS} blocks={BLOCKS} chunks={len(CHUNKS)} calib chunks={len(CALIB_CHUNKS)} "
          f"sigma={SIGMA}; {len(tasks)} tasks ({len(done)} done)", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('fork')) as ex, \
            open(out_path, 'a') as fout:
        for fut in as_completed([ex.submit(run_task, t) for t in tasks]):
            for r in fut.result():
                fout.write(json.dumps(r) + '\n')
            fout.flush()
    print(f"{tag}: done in {time.time() - t0:.0f}s", flush=True)
    return out_path


def check_control(path):
    """Rows of the control run must equal prelim_pressure.py's for the same keys."""
    key = ['task', 'fold', 'attack', 'featset', 'M']
    cols = ['acc', 'rec0', 'rec1', 'n_test', 'n_correct', 'n_train', 'T_paired_eff', 'P_paired_eff',
            'T_frac_equal', 'P_frac_equal']
    here = pd.read_json(path, lines=True)
    ref = pd.read_json(os.path.join(OUT_DIR, 'prelim_BMP280.jsonl'), lines=True)
    if 'skipped' in here:
        here = here[here.skipped.ne(True)]
    if 'skipped' in ref:
        ref = ref[ref.skipped.ne(True)]
    for ch, pre in (('T', 't'), ('P', 'p')):
        for k in ('paired_eff', 'frac_equal'):
            if f'{pre}_{k}' in here:
                here[f'{ch}_{k}'] = here[f'{pre}_{k}']
    m = here.merge(ref, on=key, suffixes=('', '_ref'))
    bad = []
    for c in cols:
        if c in m and f'{c}_ref' in m:
            a, b = m[c].to_numpy(dtype=float), m[f'{c}_ref'].to_numpy(dtype=float)
            ok = (a == b) | (np.isnan(a) & np.isnan(b))
            if not ok.all():
                bad.append((c, int((~ok).sum())))
    print(f"control: {len(m)} rows matched of {len(here)} here / {len(ref[ref.task.isin(here.task)])} in "
          f"prelim_BMP280.jsonl; mismatches: {bad or 'none'}")
    return len(m) == len(here) and not bad


def main():
    global P
    ap = argparse.ArgumentParser()
    ap.add_argument('models', nargs='*', default=list(MODELS))
    ap.add_argument('--workers', type=int, default=14)
    ap.add_argument('--blocks', type=int, default=4)
    ap.add_argument('--guard-min', type=float, default=GUARD_MS / 60000)
    ap.add_argument('--control', action='store_true')
    ap.add_argument('--until', help='leave out rows at or after this UTC time (ISO), e.g. 2026-10-22T09:03:35.600Z')
    ap.add_argument('--configs', help='comma list of config names to run (default: all)')
    ap.add_argument('--calibs', help='comma list of calibrations to run (default: all available)')
    a = ap.parse_args()
    R.load_published('LPS22HB')
    P = R.P
    if a.control:
        ok = check_control(run_model('BMP280', CONTROL, a, control=True))
        sys.exit(0 if ok else 1)
    for model in a.models:
        run_model(model, MODELS[model], a)


if __name__ == '__main__':
    main()
