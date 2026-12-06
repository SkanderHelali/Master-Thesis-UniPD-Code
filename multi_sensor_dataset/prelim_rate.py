#!/usr/bin/env python3
"""
prelim_rate.py — the rate fingerprint of the chip-paced models, and whether resampling hides it

Two controls for `prelim_generic.py`'s chip-paced (index-domain) runs:

1. TIMESTAMP-ONLY adversaries. Per wall-clock window of 51.2 s, features from the time stamps
   alone (`campaign_eval.timing_windows`), RF, leave-one-block-out on the same 4 blocks and guards
   as the value runs, three views: `count` (samples per window and the rate: the chip's oscillator),
   `steps` (median and IQR of the steps on the host's monotonic clock: the oscillator AND the read
   scheduling of the unit's bus), `all`. This is the fingerprint no value defence touches. BMP280
   (host-paced, 5.000 Hz on both units) is the negative control for `count`; its `steps` read the
   two buses' scheduling jitter, a slot property (78 % on BMP280).

2. SYNTHETIC check of TIME-DOMAIN resampling, for MSA311 and LIS3MDL (whose time stamps are real
   reads; the FIFO models' in-burst stamps are nominal). Equal-σ white noise at each unit's real
   sample times — the null "identical chips, different trim" with the noise per SAMPLE equal — is
   linearly interpolated onto one common grid (MSA311 100 Hz, LIS3MDL 20 Hz),
   cut into 51.2 s windows, given the shape features re-bound to the grid, and classified
   leave-one-block-out. The same noise in the INDEX domain (the method of the value runs) is the
   comparison column. Near 50 % means the method itself carries no rate; well above means it does,
   and that path is out.

Usage:  python prelim_rate.py [--until 2026-10-22T09:03:35.600Z] [--workers 8]
Output: prelim_rate.jsonl (one row per model/test/fold), printed summary
"""
import os
import sys
import json
import time
import argparse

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
SESSION = 's01'
WIN_MS = 51200
GUARD_MS = 30 * 60 * 1000
N_BLOCKS = 4
TIMING = {   # model: (one rail per sample, drop flags)
    'LIS3DH': ('accel_x_g', ()), 'ADXL343': ('accel_x_g', ()), 'MSA311': ('accel_x_g', ('repeat',)),
    'LIS3MDL': ('mag_x_uT', ()), 'LTR390': ('als_counts', ()), 'ENS160': ('resistance_hp0_ohm', ()),
    'BMP280': ('pressure_Pa', ()),
}
SYNTH = {'MSA311': 100.0, 'LIS3MDL': 20.0}
SEED = 2107491


def frames_for(model, until_ms):
    rail, drop = TIMING[model]
    fr, _, _ = C.model_frames(os.path.join(RAW, SESSION), model, [rail], until_ms=until_ms, drop=drop)
    return fr


def blocks_of(frames):
    t0 = min(f.ts.iloc[0] for f in frames.values()); t1 = max(f.ts.iloc[-1] for f in frames.values()) + 1
    return C.make_blocks(t0, t1, N_BLOCKS, GUARD_MS)


def block_label(t_ms, blocks):
    lab = np.full(len(t_ms), '', dtype=object)
    for name, a, b in blocks:
        lab[(t_ms >= a) & (t_ms < b)] = name
    return lab


def leave_block_out(X, y, g, blocks):
    rows = []
    for name, _, _ in blocks:
        te = g == name; tr = (g != name) & (g != '')
        if te.sum() == 0 or len(np.unique(y[te])) < 2:
            continue
        rows.append(dict(fold=name, **A.fit_eval(X[tr], y[tr], X[te], y[te], SEED, n_jobs=-1)))
    return rows


def rate_only(model, frames):
    """{view: leave-block-out rows} for the timestamp-only adversary."""
    blocks = blocks_of(frames)
    origin = int(blocks[0][1])          # one window grid for both units
    feats, ys, gs = [], [], []
    for u, f in frames.items():
        # per run: the monotonic clock restarts at a boot, and a window must not straddle runs
        for _, g in f.groupby('run', sort=False):
            w = E.timing_windows(g.ts.to_numpy(), g.mcu_millis.to_numpy(), WIN_MS, origin_ms=origin)
            w = w[w.n >= 0.9 * w.n.median()]          # the last, partial window of a run
            feats.append(w[['n', 'rate_hz', 'step_med_ms', 'step_iqr_ms']].to_numpy())
            ys.append(np.full(len(w), u - 1)); gs.append(block_label(w.start_ms.to_numpy() + WIN_MS // 2, blocks))
    X, y, g = np.vstack(feats), np.concatenate(ys), np.concatenate(gs)
    views = {'count': [0, 1], 'steps': [2, 3], 'all': [0, 1, 2, 3]}
    return {v: leave_block_out(X[:, c], y, g, blocks) for v, c in views.items()}


def unit_rates(frames):
    """Each unit's rate from the monotonic clock over its longest run."""
    out = {}
    for u, f in frames.items():
        g = max((g for _, g in f.groupby('run')), key=len)
        out[u] = (len(g) - 1) / ((g.mcu_millis.iloc[-1] - g.mcu_millis.iloc[0]) / 1e9)
    return out


def synthetic(model, frames, grid_hz, P):
    """Equal-σ white noise at each unit's real sample times: (a) linearly resampled onto one grid,
    (b) left in the index domain; shape features; leave-one-block-out."""
    rng = np.random.default_rng(SEED)
    blocks = blocks_of(frames)
    ws_t = int(round(WIN_MS / 1000 * grid_hz))
    feat_time = E.bind_features(P, ws_t, grid_hz)
    rate = float(np.mean(list(unit_rates(frames).values())))
    ws_i = E.window_length(rate)
    feat_index = E.bind_features(P, ws_i, rate)
    out = {}
    for domain in ('time', 'index'):
        feats, ys, gs = [], [], []
        for u, f in frames.items():
            for _, g in f.groupby('run', sort=False):
                t = g.mcu_millis.to_numpy() / 1e9
                wall = g.ts.to_numpy()
                x = rng.standard_normal(len(t))
                if domain == 'time':
                    # common grid on the host clock: both units' samples share it; chunks split at gaps
                    cut = np.flatnonzero(np.diff(t) > 30.0) + 1
                    for seg in np.split(np.arange(len(t)), cut):
                        if len(seg) < 2:
                            continue
                        grid = np.arange(np.ceil(t[seg[0]] * grid_hz), np.floor(t[seg[-1]] * grid_hz)) / grid_hz
                        xs = np.interp(grid, t[seg], x[seg])
                        wl = np.interp(grid, t[seg], wall[seg])
                        for i in range(0, len(xs) - ws_t, ws_t // 2):
                            feats.append(list(feat_time(A.guarded_demean(xs[i:i + ws_t])).values()))
                            ys.append(u - 1); gs.append(block_label(np.array([wl[i]]), blocks)[0])
                else:
                    for i in range(0, len(x) - ws_i, ws_i // 2):
                        feats.append(list(feat_index(A.guarded_demean(x[i:i + ws_i])).values()))
                        ys.append(u - 1); gs.append(block_label(np.array([wall[i]]), blocks)[0])
        X = np.nan_to_num(np.array(feats, dtype=float))
        out[domain] = leave_block_out(X, np.array(ys), np.array(gs, dtype=object), blocks)
    return out, dict(grid_hz=grid_hz, ws_time=ws_t, ws_index=ws_i, rate_hz=rate)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--until', default='2026-10-22T09:03:35.600Z')
    ap.add_argument('models', nargs='*', default=list(TIMING))
    a = ap.parse_args()
    until_ms = int(pd.Timestamp(a.until).value // 10 ** 6)
    R.load_published('LPS22HB')
    out_path = os.path.join(OUT_DIR, 'prelim_rate.jsonl')
    with open(out_path, 'a') as fout:
        for model in a.models:
            t0 = time.time()
            fr = frames_for(model, until_ms)
            rates = unit_rates(fr)
            res = rate_only(model, fr)
            line = []
            for view, rows in res.items():
                for r in rows:
                    fout.write(json.dumps(dict(model=model, test=f'timestamps_{view}', until_ms=until_ms,
                                               rate_u1=rates[1], rate_u2=rates[2], **r)) + '\n')
                effs = [r['eff'] for r in rows]
                line.append(f"{view} {100 * np.mean(effs):.1f} % ({100 * min(effs):.0f}–{100 * max(effs):.0f})")
            print(f"{model}: rates {rates[1]:.3f} / {rates[2]:.3f} Hz; timestamp-only adversary: " + ', '.join(line), flush=True)
            if model in SYNTH:
                res, info = synthetic(model, fr, SYNTH[model], R.P)
                for dom, rr in res.items():
                    for r in rr:
                        fout.write(json.dumps(dict(model=model, test=f'synthetic_{dom}', until_ms=until_ms, **info, **r)) + '\n')
                    e = [r['eff'] for r in rr]
                    print(f"   synthetic white noise, {dom} domain: {100 * np.mean(e):.1f} % ({100 * min(e):.0f}–{100 * max(e):.0f})",
                          flush=True)
            fout.flush()
            print(f"   ({time.time() - t0:.0f} s)", flush=True)


if __name__ == '__main__':
    main()
