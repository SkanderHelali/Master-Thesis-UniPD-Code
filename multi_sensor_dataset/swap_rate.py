#!/usr/bin/env python3
"""
swap_rate.py: the time-stamp-only adversary across sessions and across the position swap

`prelim_rate.py` shows on s01 (leave-one-block-out) that the time stamps alone identify the units:
the sample COUNT per 51.2 s window (the chip's oscillator) on the chip-paced models, and the STEP
statistics (median and IQR of the steps on the host's monotonic clock) on every model stamped per read,
the host-paced BMP280 included (the two buses schedule their reads differently: read as a slot property).
The swap separates the two readings. Trained before the swap, tested after it, RAW accuracy against the
unit labels: ≈ 100 % follows the device, ≈ 0 % follows the slot (a count adversary that scores well on s01
may be reading the slot, not the trim; this is that test).

Same windows and features as prelim_rate (`campaign_eval.timing_windows`, 51.2 s on one grid per session
for both units, per run, the last partial window of a run dropped; views count / steps / all; RF with the
pressure dataset's seed), the same session windows as swap_eval (s01 to its cutoff, s02 from 16:28, s03 from
its start + 30 min). Directions: s01→s02 and s02→s01 (no swap: the baseline), pre→s03 (train s01 + s02) and s03→pre.

`--s04 clean|all` runs s04_swapped instead, in swap_eval's window (to the power cut; `clean`
without its hot stretches): pre→s04, s04→pre, s03→s04, s04→s03, into its own files. A timing window
that overlaps a left-out stretch is dropped (it would count short and read as a slower chip), and a unit's
rate is read over its longest stretch between cuts.

Models: prelim_rate's seven (six chip-paced, BMP280), the other two pressure pairs (unswapped controls),
and the swapped host-paced models stamped per read on the mux buses (MLX90393, VL53L0X, APDS9960,
VCNL4040, VEML7700, TSL2591, SGP40) plus the AGS02MA (own GPIO bus pair). TMAG5273 is left out (≈ 150 M
rows; MLX90393 is the host-paced magnetometer here).

Usage:  python swap_rate.py [MODEL ...] [--s04 clean|all]
Output: swap/rate.jsonl (one row per model / view / direction), swap/rate_meta.json (rates, window counts);
        with --s04 V: swap/rate_s04_V.jsonl, swap/rate_s04_V_meta.json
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import campaign_data as C                    # noqa: E402
import campaign_eval as E                    # noqa: E402
import cross_session as X                    # noqa: E402
import prelim_rate as PR                     # noqa: E402
import swap_eval as S                        # noqa: E402
import apx_pipeline as A                     # noqa: E402  (prelim_rate puts the revalidation folder on the path)

OUT = os.path.join(S.SWAP_OUT, 'rate.jsonl')
TIMING = dict(PR.TIMING)
TIMING.update({'MS5607': ('pressure_Pa', ()), 'LPS22HB': ('pressure_Pa', ()),
               'MLX90393': ('mag_x_uT', ()), 'VL53L0X': ('range_mm', ()), 'APDS9960': ('prox_counts', ()),
               'VCNL4040': ('prox_counts', ()), 'VEML7700': ('als_counts', ()), 'TSL2591': ('full_counts', ()),
               'SGP40': ('sraw_ticks', ()), 'AGS02MA': ('resistance_ohm', ())})
SESSIONS = S.PRE + [S.S03]
DIRECTIONS = {'s01s02': (['s01'], ['s02']), 's02s01': (['s02'], ['s01']),
              'pre_s03': (S.PRE, [S.S03]), 's03_pre': ([S.S03], S.PRE)}
S04_SESSIONS = S.PRE + [S.S03, S.S04]
S04_DIRECTIONS = {'pre_s04': (S.PRE, [S.S04]), 's04_pre': ([S.S04], S.PRE),
                  's03s04': ([S.S03], [S.S04]), 's04s03': ([S.S04], [S.S03])}
S04_MODE = {'clean': 'primary04', 'all': 'primary04_all'}
VIEWS = {'count': ['n', 'rate_hz'], 'steps': ['step_med_ms', 'step_iqr_ms'],
         'all': ['n', 'rate_hz', 'step_med_ms', 'step_iqr_ms']}


def clear_of(starts, intervals, win_ms=PR.WIN_MS):
    """Mask of the windows [start, start + win_ms) that overlap none of the [a, b) intervals."""
    starts = np.asarray(starts)
    m = np.ones(len(starts), bool)
    for a, b in intervals:
        m &= ~((starts < b) & (starts + win_ms > a))
    return m


def run_windows(f, origin, win_ms=PR.WIN_MS, exclude=()):
    """Timing windows of one unit's frame, per run (the monotonic clock restarts at a boot), the last
    partial window of each run dropped, as prelim_rate.rate_only does; before that, the windows that overlap
    an excluded stretch."""
    out = []
    for run, g in f.groupby('run', sort=False):
        w = E.timing_windows(g.ts.to_numpy(), g.mcu_millis.to_numpy(), win_ms, origin_ms=origin)
        w = w[clear_of(w.start_ms.to_numpy(), exclude, win_ms)]
        w = w[w.n >= 0.9 * w.n.median()]
        out.append(w.assign(run=str(run), slot=str(g['slot'].iloc[0])))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def segment_rates(frames, intervals):
    """prelim_rate.unit_rates over each unit's longest stretch: a run, cut at the excluded stretches (across
    a removed stretch the count stops while the monotonic clock runs on)."""
    if not intervals:
        return PR.unit_rates(frames)
    ends = np.sort([b for _, b in intervals])
    return PR.unit_rates({u: f.assign(run=f['run'].astype(str) + '#' +
                                      np.searchsorted(ends, f['ts'].to_numpy(), side='right').astype(str))
                          for u, f in frames.items()})


def session_windows(model, session, raw=X.RAW):
    """(windows of both units with unit, session, run, slot columns; {unit: rate Hz from the monotonic
    clock over the longest stretch}) for the analysed part of one session."""
    rail, drop = TIMING[model]
    a, b = X.window_ms(session)
    ex = X.excluded_ms(session)
    fr, _, _ = C.model_frames(os.path.join(raw, session), model, [rail], until_ms=b, drop=drop)
    fr = X.drop_intervals(X.clip_frames(fr, a, b), ex)
    origin = a if a is not None else min(int(f.ts.iloc[0]) for f in fr.values())
    ws = [run_windows(f, origin, exclude=ex).assign(unit=int(u), session=session) for u, f in sorted(fr.items())]
    return pd.concat(ws, ignore_index=True), segment_rates(fr, ex)


def evaluate(W, train, test, seed=PR.SEED):
    """{view: fit_eval row} training on the windows of `train` sessions, testing on `test`; labels = unit − 1."""
    tr, te = W.session.isin(train).to_numpy(), W.session.isin(test).to_numpy()
    y = W.unit.to_numpy() - 1
    out = {}
    for view, cols in VIEWS.items():
        Xv = W[cols].to_numpy(dtype=float)
        out[view] = A.fit_eval(Xv[tr], y[tr], Xv[te], y[te], seed, n_jobs=-1)
    return out


def model_rows(model, W, rates, directions=DIRECTIONS, sessions=SESSIONS):
    rows = []
    for d, (train, test) in directions.items():
        for view, r in evaluate(W, train, test).items():
            rows.append(dict(model=model, test=f'timestamps_{view}', direction=d, train=train, test_sessions=test,
                             n_train=int(W.session.isin(train).sum()), **r))
    slots = {s: {int(u): sorted(set(g.slot)) for u, g in W[W.session == s].groupby('unit')} for s in sessions}
    meta = dict(rates_hz={s: {int(u): v for u, v in r.items()} for s, r in rates.items()}, slots=slots,
                n_windows={s: {int(u): int(n) for u, n in W[W.session == s].groupby('unit').size().items()}
                           for s in sessions})
    return rows, meta


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('models', nargs='*', default=list(TIMING))
    ap.add_argument('--s04', choices=list(S04_MODE), help='s04 instead of s03, its hot stretches left out or kept')
    a = ap.parse_args(argv)
    if a.s04:
        S.configure(S04_MODE[a.s04])
        out, mp = (os.path.join(S.SWAP_OUT, f'rate_s04_{a.s04}{x}') for x in ('.jsonl', '_meta.json'))
        sessions, directions = S04_SESSIONS, S04_DIRECTIONS
    else:
        S.configure('primary')
        out, mp = OUT, os.path.join(S.SWAP_OUT, 'rate_meta.json')
        sessions, directions = SESSIONS, DIRECTIONS
    S.check_swap_record()
    os.makedirs(S.SWAP_OUT, exist_ok=True)
    metas = json.load(open(mp)) if os.path.exists(mp) else {}
    done = {json.loads(l)['model'] for l in open(out)} if os.path.exists(out) else set()
    for model in a.models:
        if model in done:
            print(f'{model}: done already', flush=True)
            continue
        t0 = time.time()
        parts, rates = [], {}
        for s in sessions:
            w, rates[s] = session_windows(model, s)
            parts.append(w)
        rows, metas[model] = model_rows(model, pd.concat(parts, ignore_index=True), rates, directions, sessions)
        with open(out, 'a') as f:
            for r in rows:
                f.write(json.dumps(r) + '\n')
        json.dump(metas, open(mp, 'w'), indent=1)
        cells = {(r['direction'], r['test'][11:]): r['acc'] for r in rows}
        print(f"{model}: rates " + ', '.join(f"{s} {v[1]:.3f}/{v[2]:.3f}" for s, v in rates.items()) + '; raw acc ' +
              ', '.join(f"{v} {d} {100 * cells[(d, v)]:.1f}" for v in VIEWS for d in directions) +
              f' ({time.time() - t0:.0f} s)', flush=True)
    return 0


if __name__ == '__main__':  # pragma: no cover
    sys.exit(main())
