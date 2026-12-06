#!/usr/bin/env python3
"""
prelim_pressure.py: the three pressure pairs in s01 of the multi-sensor dataset

One session (s01, ≈ 65 h, one continuous deployment), before the position swap, so:
* the split is leave-one-BLOCK-out: s01 cut into K chronological blocks with a guard band between
  them, not leave-session-out;
* every separation reads "unit OR slot", since the units have not been swapped within s01;
* one RF seed (the pressure dataset's SEED), no seed spread.

The pairs are the pressure dataset's physical units (BMP280, MS5607 on HW-291 boards, LPS22HB) on the
new rig: own bus per slot, host-paced at 5.000 Hz (asserted below), so the pressure dataset's window rule
(WS = 256, SS = 128 at fs = 5) and its feature extractor apply unchanged. Those primitives are
bound from the sweep module (`win_feats_opt`, `wavelet_notch_naive`, `SEED`, `WS`, `SS`,
identical in the three pressure modules) through
`revalidate_sweeps_multiseed.load_published`, as `calibrated_pipeline.py` does; everything else
comes from `apx_pipeline.py` (guarded demean, level features, calibration, RF, persistent
observer, paired diagnostic) and `campaign_data.py` (the loader).

  calibration   none · calibseg: offset from calib_20261019b after its first 30 min
                · train: offset from the training blocks of each fold
  defences      clean · QT alone · WNN+QT at Δ_T in DT_GRID (dyadic 0.25 interleaved with
                non-dyadic steps), Δ_P = this sensor's empirical noise floor; Δ_P × {0.5, 2, 4}
                once at Δ_T = 0.35 (to confirm the floor is a floor)
  adversaries   per-window RF on shape / level / both · persistent observer M ∈ {16, 64, 128}
                (random windows within a chunk) · aligned-stream "who is higher"
  per cell      effective accuracy and per-class recall, flat-window fraction per unit and
                channel, MAE vs the calibrated raw stream

Usage:  python prelim_pressure.py [BMP280 MS5607 LPS22HB] [--workers 14] [--blocks 4] [--guard-min 30] [--quick]
                                 [--until 2026-10-22T09:03:35.600Z | none]
Output: prelim_<SENSOR>.jsonl (one row per cell/fold/adversary), prelim_<SENSOR>_meta.json
        (inventory, noise floors, offsets, blocks, the control numbers)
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
import apx_pipeline as A                     # noqa: E402
import revalidate_sweeps_multiseed as R      # noqa: E402

RAW = os.path.join(OUT_DIR, 'raw')
SESSION, CALIB = 's01', 'calib_20261019b'
RAILS = ['temperature_C', 'pressure_Pa']
PUB_DP = {'BMP280': 3.0, 'MS5607': 4.0, 'LPS22HB': 2.0}      # the pressure dataset's Δ_P, for comparison only
DT_GRID = [0.10, 0.20, 0.24, 0.25, 0.26, 0.35, 0.50, 1.00]
DP_MULTS = [0.5, 2.0, 4.0]
CALIBS = ['none', 'calibseg', 'train']
M_PERSIST = [16, 64, 128]
PERSIST_FEATSETS = ['shape', 'both']
GUARD_MS = 30 * 60 * 1000          # between blocks, each side
CALIB_SKIP_MS = 30 * 60 * 1000     # discard the first 30 min of the calibration segment
PAIR_TOL_MS = 1000                 # window starts of the two units matched within this
# s01 is read up to here by default: the hour before file copies from the Pi heated it
# (--until none reads all of it).
CUTOFF = '2026-10-22T09:03:35.600Z'
RESUME_KEYS = ('inventory', 'blocks', 'n_chunks', 'noise_floor', 'press_step')

# set in main(), inherited by the forked workers
SENSOR = None
CHUNKS = None
CALIB_CHUNKS = None
BLOCKS = None
DP_FLOOR = None
P = None


def configs(dp, quick=False):
    c = [('clean', False, None, None),
         ('qt_0.25', False, 0.25, dp), ('qt_0.35', False, 0.35, dp)]
    c += [(f'hyb_{dt:.2f}', True, dt, dp) for dt in DT_GRID]
    c += [(f'hyb_0.35_dp{m:g}x', True, 0.35, round(dp * m, 3)) for m in DP_MULTS]
    return [x for x in c if x[0] in ('clean', 'qt_0.35', 'hyb_0.25', 'hyb_0.35')] if quick else c


def constants(calib, fold):
    if calib == 'none':
        return None
    if calib == 'calibseg':
        return A.offset_constants(CALIB_CHUNKS, ['calib'])
    return A.offset_constants(CHUNKS, [b for b in BLOCKS if b != fold])


def build_stream(cfg, calib, fold):
    """Calibrate → defend → window → features for every chunk of s01."""
    name, wnn, dT, dP = cfg
    const = constants(calib, fold)
    feats, meta = [], []
    tot = 0; sae_t = sae_p = 0.0
    for ci, ch in enumerate(CHUNKS):
        u = int(ch['sensor_id'])
        t_cal = A.apply_calibration(ch['temperature_C'], u, 'temperature_C', const)
        p_cal = A.apply_calibration(ch['pressure_Pa'], u, 'pressure_Pa', const)
        t_def = A.wnn_qt(t_cal, dT, P.wavelet_notch_naive, wnn=wnn)
        p_def = A.wnn_qt(p_cal, dP, P.wavelet_notch_naive, wnn=wnn)
        tot += len(t_cal)
        sae_t += float(np.sum(np.abs(t_def - t_cal))); sae_p += float(np.sum(np.abs(p_def - p_cal)))
        for j, i in enumerate(A.window_starts(len(t_def), P.WS, P.SS)):
            wt = t_def[i:i + P.WS]; wp = p_def[i:i + P.WS]
            feats.append(A.window_features(wt, wp, P.win_feats_opt, guard=True))
            meta.append((ci, u - 1, ch['label'], j, int(ch['ts'][i]),
                         bool(np.ptp(wt) == 0), bool(np.ptp(wp) == 0)))
    X = pd.DataFrame(feats).fillna(0)
    meta = pd.DataFrame(meta, columns=['chunk', 'device', 'session', 'idx', 't0', 'flat_T', 'flat_P'])
    const_info = None if const is None else {ch: {u: const[ch][u] for u in (1, 2)} for ch in RAILS}
    return X, meta, dict(temp_mae=sae_t / tot, press_mae=sae_p / tot), const_info


def flat_fractions(meta, mask):
    m = meta[mask]
    return {f'flat_{c}_u{d + 1}': float(m.loc[m.device == d, f'flat_{c}'].mean()) if (m.device == d).any() else None
            for c in ('T', 'P') for d in (0, 1)}


def run_task(args):
    cfg, calib, folds = args
    t0 = time.time()
    name, wnn, dT, dP = cfg
    X, meta, utility, const_info = build_stream(cfg, calib, folds[0] if calib == 'train' else None)
    views = A.feature_columns(list(X.columns))
    Xv = {k: X[v].values for k, v in views.items()}
    base = dict(sensor=SENSOR, config=name, wnn=wnn, temp_step=dT, press_step=dP, calib=calib,
                task=f'{name}|{calib}|{"+".join(folds)}', const=json.dumps(const_info), **utility,
                **flat_fractions(meta, np.ones(len(meta), bool)))
    rows = []
    y = meta.device.values
    for fold in folds:
        te = (meta.session == fold).values; tr = ~te
        if te.sum() == 0 or len(np.unique(y[te])) < 2:
            continue
        fb = dict(base, fold=fold, n_train=int(tr.sum()), n_windows_test=int(te.sum()),
                  **{f'test_{k}': v for k, v in flat_fractions(meta, te).items()})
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
        # aligned-stream comparison on the held-out block: windows of the two units matched by start time
        m1 = meta[(meta.session == fold) & (meta.device == 0)].sort_values('t0')
        m2 = meta[(meta.session == fold) & (meta.device == 1)].sort_values('t0')
        i, j = C.align_nearest(m1.t0.values, m2.t0.values, PAIR_TOL_MS)
        a, b = m1.index.values[i], m2.index.values[j]
        dT_ = A.paired_level_diagnostic(X.loc[a, 'tL_mean'].values, X.loc[b, 'tL_mean'].values)
        dP_ = A.paired_level_diagnostic(X.loc[a, 'pL_mean'].values, X.loc[b, 'pL_mean'].values)
        rows.append(dict(fb, featset='level', attack='paired_level', M=1,
                         n_unpaired=int(len(m1) + len(m2) - 2 * len(i)),
                         **{f'T_{k}': v for k, v in dT_.items()}, **{f'P_{k}': v for k, v in dP_.items()}))
    print(f"  done {base['task']:44s} {len(rows):3d} rows  {time.time() - t0:5.0f}s", flush=True)
    return rows


def clip_until(rows, until_ms):
    """Sample rows strictly before `until_ms` (prelim_generic.load_frames' rule); all of them for None."""
    return rows if until_ms is None else rows[rows['ts'] < until_ms]


def check_resume(meta_path, meta, n_done, keys=RESUME_KEYS):
    """Resuming appends to rows computed on the input described by the saved meta: refuse when the new input
    differs in any of `keys`. Nothing to check with no saved meta or no rows done."""
    if not n_done or not os.path.exists(meta_path):
        return
    old = json.load(open(meta_path))
    new = json.loads(json.dumps(meta, default=str))
    bad = [k for k in keys if old.get(k) != new.get(k)]
    if bad:
        raise SystemExit(f'{meta_path}: {n_done} tasks done on a different input ({", ".join(bad)} differ); '
                         'refusing to resume. Move the old results aside first.')


def load(sensor, n_blocks, guard_ms=GUARD_MS, until_ms=None):
    rows = clip_until(C.read_model(os.path.join(RAW, SESSION), sensor, RAILS), until_ms)
    frames, dropped = C.unit_frames(rows, RAILS)
    inv = C.inventory(frames)
    for u, v in inv.items():
        assert abs(v['median_step_ms'] - 200.0) < 1e-9, f'{sensor}-{u} is not at 5 Hz: {v}'
    t_start = min(f.ts.iloc[0] for f in frames.values()); t_end = max(f.ts.iloc[-1] for f in frames.values()) + 1
    blocks = C.make_blocks(t_start, t_end, n_blocks, guard_ms)
    chunks = C.to_chunks(frames, RAILS, SESSION, blocks=blocks)
    cal_frames, cal_dropped = C.unit_frames(C.read_model(os.path.join(RAW, CALIB), sensor, RAILS), RAILS)
    cal_chunks = C.to_chunks(cal_frames, RAILS, 'calib', skip_ms=CALIB_SKIP_MS)
    floors = {rail: {u: C.noise_floor(chunks, rail, u) for u in (1, 2)} for rail in RAILS}
    dp = round(float(np.mean([floors['pressure_Pa'][u][0] for u in (1, 2)])), 3)
    # raw inter-unit offsets (unit 1 − unit 2) per block and in the calibration segment
    offs = {}
    for lab, chs in [(b[0], [c for c in chunks if c['label'] == b[0]]) for b in blocks] + [('calib', cal_chunks)]:
        m = {u: {r: np.concatenate([c[r] for c in chs if c['sensor_id'] == u]).mean() for r in RAILS} for u in (1, 2)}
        offs[lab] = {r: float(m[1][r] - m[2][r]) for r in RAILS}
    meta = dict(sensor=sensor, session=SESSION, calib_session=CALIB, inventory=inv, dropped_partial=dropped,
                calib_inventory=C.inventory(cal_frames), calib_dropped_partial=cal_dropped,
                blocks=[dict(name=n, start_ms=a, end_ms=b, hours=(b - a) / 3.6e6) for n, a, b in blocks],
                guard_ms=guard_ms, calib_skip_ms=CALIB_SKIP_MS, until_ms=until_ms,
                n_chunks=len(chunks), n_calib_chunks=len(cal_chunks),
                noise_floor={r: {u: dict(std=v[0], robust=v[1]) for u, v in d.items()} for r, d in floors.items()},
                press_step=dp, published_press_step=PUB_DP[sensor], offsets_u1_minus_u2=offs)
    return chunks, cal_chunks, [b[0] for b in blocks], dp, meta


def main():
    global SENSOR, CHUNKS, CALIB_CHUNKS, BLOCKS, DP_FLOOR, P
    ap = argparse.ArgumentParser()
    ap.add_argument('sensors', nargs='*', default=list(PUB_DP))
    ap.add_argument('--workers', type=int, default=14)
    ap.add_argument('--blocks', type=int, default=4)
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--guard-min', type=float, default=GUARD_MS / 60000)
    ap.add_argument('--until', default=CUTOFF, help=f'use s01 before this UTC time (default {CUTOFF}; "none": all)')
    a = ap.parse_args()
    until_ms = None if a.until == 'none' else int(pd.Timestamp(a.until).value // 10 ** 6)
    R.load_published('LPS22HB')
    P = R.P
    for sensor in a.sensors:
        SENSOR = sensor
        CHUNKS, CALIB_CHUNKS, BLOCKS, DP_FLOOR, meta = load(sensor, a.blocks, int(a.guard_min * 60000), until_ms)
        suffix = '_quick' if a.quick else ''
        meta_path = os.path.join(OUT_DIR, f'prelim_{sensor}{suffix}_meta.json')
        out_path = os.path.join(OUT_DIR, f'prelim_{sensor}{suffix}.jsonl')
        n_done = sum(1 for _ in open(out_path)) if os.path.exists(out_path) else 0
        check_resume(meta_path, meta, n_done)
        with open(meta_path, 'w') as f:
            json.dump(meta, f, indent=1, default=str)
        print(f"{sensor}: blocks={BLOCKS} chunks={len(CHUNKS)} calib chunks={len(CALIB_CHUNKS)} "
              f"Δ_P floor={DP_FLOOR} Pa (published {PUB_DP[sensor]})", flush=True)
        tasks = []
        for cfg in configs(DP_FLOOR, a.quick):
            tasks.append((cfg, 'none', BLOCKS))
            tasks.append((cfg, 'calibseg', BLOCKS))
            tasks += [(cfg, 'train', [b]) for b in BLOCKS]
        done = set()
        if os.path.exists(out_path):
            for line in open(out_path):
                done.add(json.loads(line)['task'])
        tasks = [t for t in tasks if f'{t[0][0]}|{t[1]}|{"+".join(t[2])}' not in done]
        print(f"{sensor}: {len(tasks)} tasks ({len(done)} done), {a.workers} workers", flush=True)
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context('fork')) as ex, \
                open(out_path, 'a') as fout:
            for fut in as_completed([ex.submit(run_task, t) for t in tasks]):
                for r in fut.result():
                    fout.write(json.dumps(r) + '\n')
                fout.flush()
        print(f"{sensor}: done in {time.time() - t0:.0f}s", flush=True)


if __name__ == '__main__':
    main()
