#!/usr/bin/env python3
"""
cross_session.py: cross-session evaluation, train on one session, test on another

`prelim_pressure.py` and `prelim_generic.py` evaluate s01 alone, leave-one-BLOCK-out over four
chronological blocks. This driver runs the same pipelines unchanged (configs, defence, features,
adversaries, calibrations, the rounding of constants to the channel's lattice) with the chunks
labelled by SESSION instead of block, so the split becomes leave-one-SESSION-out: with s01 and s02,
"train s01 → test s02" and "train s02 → test s01". `calib = train` estimates the offset constants on
the training session; `calibseg` uses calib_20261019b (before s01) for both directions, i.e. a
one-time calibration three days or more before the data it corrects.

Only the two `load` functions are replaced (`xload_pressure`, `xload_generic`); `run_task`,
`build_stream`, `configs`, `constants` are the block-out code, called through the modules. The
self-check (`--self-check`) re-runs prelim_generic's own block-out path for one model and requires
its rows to equal the stored `prelim_<MODEL>.jsonl`, so the patching cannot have changed the
path it does not mean to touch.

Session windows (`WINDOWS`): s01 ends at the 09:03:35.600 UTC cutoff (the
copies from the Pi began at 09:13, heated it and disturbed BMP280-2); s02 starts 30 min after the
cardboard divider was fitted beside the Pi (15:50–15:58), and no copy ran during
it (BMP280-2's per-minute noise never left its floor, CPU 60–64 °C). Each
session's chunks are asserted to lie inside its window. A window may also carry `exclude`, a list of
[start, end) stretches left out inside it (s04's hot hours, swap_eval); the removed stretch is a gap over
30 s, so it ends a chunk, and no chunk may overlap one. A window without `exclude` is used whole.

Pooled across sessions, as across blocks: the noise floor σ (the QT step unit), the value
lattice and, for chip-paced models, the mean rate that sets the window length. These are defence
parameters estimated on all the data, not on the training session alone.

Raw accuracy is kept per direction (`acc` in every row): an inter-unit offset whose sign changed
between sessions reads below 50 %, which the effective accuracy max(acc, 1 − acc) hides; the
summary shows both. After the position swap the same column says whether the fingerprint follows
the device (stays high) or the slot (inverts).

Usage:  python cross_session.py [MODEL ...] [--sessions s01,s02] [--workers 14]
                                [--configs ...] [--calibs ...] [--span-h H]
        python cross_session.py --self-check AGS02MA
Output: xsess/prelim_<MODEL>.jsonl + xsess/prelim_<MODEL>_meta.json
"""
import os
import sys
import json
import time
import tempfile
import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import campaign_data as C                    # noqa: E402
import prelim_pressure as PP                 # noqa: E402
import prelim_generic as PG                  # noqa: E402

RAW = os.path.join(HERE, 'raw')
XOUT = os.path.join(HERE, 'xsess')
PRESSURE = ['BMP280', 'MS5607', 'LPS22HB']
CUTOFF_22OCT = '2026-10-22T09:03:35.600Z'
WINDOWS = {
    's01': dict(start=None, end=CUTOFF_22OCT,
                why='the s01 cutoff: the hour before the file copies from the Pi'),
    's02': dict(start='2026-10-22T16:28:00Z', end=None,
                why='divider fitted 15:50–15:58 + 30 min settling; no copy during s02'),
    's03_swapped': dict(start=None, end=None, why='after calib_20261024, nobody at the rig'),
}
CALIB = 'calib_20261019b'


# Helpers
def to_ms(iso):
    return None if iso is None else int(pd.Timestamp(iso).value // 10 ** 6)


def window_ms(session, windows=WINDOWS):
    """(start_ms, end_ms) of a session's analysed stretch; None = open (a session not listed is
    used whole)."""
    w = windows.get(session, {})
    return to_ms(w.get('start')), to_ms(w.get('end'))


def excluded_ms(session, windows=WINDOWS):
    """The [start_ms, end_ms) stretches left out inside a session's window (its `exclude`); [] if none."""
    return [(to_ms(a), to_ms(b)) for a, b in windows.get(session, {}).get('exclude', ())]


def in_intervals(ts, intervals):
    """Mask of the stamps inside any [a, b) of `intervals`."""
    ts = np.asarray(ts)
    m = np.zeros(len(ts), bool)
    for a, b in intervals:
        m |= (ts >= a) & (ts < b)
    return m


def drop_intervals(frames, intervals):
    """Per-unit frames without the rows inside any of the [a, b) intervals."""
    if not intervals:
        return frames
    return {u: f[~in_intervals(f['ts'].to_numpy(), intervals)].reset_index(drop=True) for u, f in frames.items()}


def clip_frames(frames, start_ms=None, end_ms=None):
    """Per-unit frames restricted to start_ms <= ts < end_ms (None = open)."""
    out = {}
    for u, f in frames.items():
        keep = np.ones(len(f), bool)
        if start_ms is not None:
            keep &= f['ts'].to_numpy() >= start_ms
        if end_ms is not None:
            keep &= f['ts'].to_numpy() < end_ms
        out[u] = f[keep].reset_index(drop=True)
    return out


def cap_span(frames, span_h):
    """Frames cut to the first span_h hours from the session's first stamp (both units together)."""
    if span_h is None:
        return frames
    t0 = min(int(f['ts'].iloc[0]) for f in frames.values() if len(f))
    return clip_frames(frames, None, t0 + int(span_h * 3.6e6))


def session_chunks(frames_by_session, rails, windows=WINDOWS):
    """apx chunks of every session, labelled by session, and a check that each lies in its window and
    clear of its excluded stretches."""
    chunks = []
    for s, frames in frames_by_session.items():
        cs = C.to_chunks(frames, rails, s)
        a, b = window_ms(s, windows)
        ex = excluded_ms(s, windows)
        for c in cs:
            assert a is None or c['ts'][0] >= a, f'{s}: a chunk starts before its window'
            assert b is None or c['ts'][-1] < b, f'{s}: a chunk ends after its window'
            for x, y in ex:
                assert c['ts'][-1] < x or c['ts'][0] >= y, f'{s}: a chunk overlaps an excluded stretch'
        chunks += cs
    return chunks


def offsets(groups, rails):
    """Raw unit 1 − unit 2 mean per group of chunks."""
    out = {}
    for lab, chs in groups:
        m = {u: {r: float(np.concatenate([c[r] for c in chs if c['sensor_id'] == u]).mean()) for r in rails}
             for u in (1, 2)}
        out[lab] = {r: m[1][r] - m[2][r] for r in rails}
    return out


# Loaders: the block-out ones, with sessions in place of blocks
SESSIONS = ['s01', 's02']
SPAN_H = None


def _sessions_frames(read):
    """{session: frames} after the window, its excluded stretches and the optional span cap, and
    per-session notes."""
    by, notes = {}, {}
    for s in SESSIONS:
        a, b = window_ms(s)
        frames, extra = read(os.path.join(RAW, s), b)
        frames = cap_span(drop_intervals(clip_frames(frames, a, b), excluded_ms(s)), SPAN_H)
        by[s] = frames
        notes[s] = dict(window=WINDOWS.get(s), span_cap_h=SPAN_H, inventory=C.inventory(frames), **extra)
    return by, notes


def xload_pressure(sensor, n_blocks=None, guard_ms=None):
    def read(d, end_ms):
        fr, dropped = C.unit_frames(C.read_model(d, sensor, PP.RAILS), PP.RAILS)
        return fr, dict(dropped_partial=dropped)
    by, notes = _sessions_frames(read)
    for s, frames in by.items():
        for u, v in C.inventory(frames).items():
            assert abs(v['median_step_ms'] - 200.0) < 1e-9, f'{sensor}-{u} is not at 5 Hz in {s}: {v}'
    chunks = session_chunks(by, PP.RAILS)
    cal_frames, cal_dropped = C.unit_frames(C.read_model(os.path.join(RAW, CALIB), sensor, PP.RAILS), PP.RAILS)
    cal_chunks = C.to_chunks(cal_frames, PP.RAILS, 'calib', skip_ms=PP.CALIB_SKIP_MS)
    floors = {rail: {u: C.noise_floor(chunks, rail, u) for u in (1, 2)} for rail in PP.RAILS}
    dp = round(float(np.mean([floors['pressure_Pa'][u][0] for u in (1, 2)])), 3)
    groups = [(s, [c for c in chunks if c['label'] == s]) for s in SESSIONS] + [('calib', cal_chunks)]
    meta = dict(sensor=sensor, sessions=SESSIONS, session_notes=notes, calib_session=CALIB,
                calib_inventory=C.inventory(cal_frames), calib_dropped_partial=cal_dropped,
                calib_skip_ms=PP.CALIB_SKIP_MS, n_chunks=len(chunks), n_calib_chunks=len(cal_chunks),
                noise_floor={r: {u: dict(std=v[0], robust=v[1]) for u, v in d.items()} for r, d in floors.items()},
                press_step=dp, published_press_step=PP.PUB_DP[sensor], offsets_u1_minus_u2=offsets(groups, PP.RAILS))
    return chunks, cal_chunks, list(SESSIONS), dp, meta


def xload_generic(model, spec, n_blocks=None, guard_ms=None, until_ms=None):
    raw_rails = spec['rails']
    chip = spec.get('paced') == 'chip'

    def read(d, end_ms):
        fr, dropped, rule, counts = PG.load_frames(d, model, raw_rails, spec, end_ms)
        return fr, dict(dropped_partial=dropped, dropped_rules=rule, flag_counts=counts,
                        measured_rate_hz=PG.measured_rates(fr))
    by, notes = _sessions_frames(read)
    rates = {s: n['measured_rate_hz'] for s, n in notes.items()}
    if chip:
        spec = dict(spec, rails=raw_rails + list(spec.get('derived', {})),
                    fs=float(np.mean([r for rs in rates.values() for r in rs.values()])))
    else:
        for s, frames in by.items():
            for u, v in C.inventory(frames).items():
                assert abs(v['median_step_ms'] - 1000.0 / spec['fs']) <= 1.0, f'{model}-{u} not at {spec["fs"]} Hz in {s}'
    rails = spec['rails']
    chunks = session_chunks(by, rails)
    del by
    cal_chunks, cal_meta = [], None
    if os.path.isdir(os.path.join(RAW, CALIB)):
        cf, cd, crd, _ = PG.load_frames(os.path.join(RAW, CALIB), model, raw_rails, spec)
        if len(cf) == 2:
            cal_chunks = C.to_chunks(cf, rails, 'calib', skip_ms=PG.CALIB_SKIP_MS)
            cal_meta = dict(inventory=C.inventory(cf), dropped_partial=cd, dropped_rules=crd)
    sigma, floors = {}, {}
    for r in rails:
        fl = {u: C.noise_floor(chunks, r, u) for u in (1, 2)}
        floors[r] = {u: dict(std=v[0], robust=v[1]) for u, v in fl.items()}
        s = float(np.mean([fl[u][0] for u in (1, 2)]))
        if s == 0:
            d = np.concatenate([np.abs(np.diff(c[r])) for c in chunks])
            s = float(d[d > 0].min()) if (d > 0).any() else 0.0
        sigma[r] = s or None
    groups = [(s, [c for c in chunks if c['label'] == s]) for s in SESSIONS] + \
             ([('calib', cal_chunks)] if cal_chunks else [])
    meta = dict(model=model, sessions=SESSIONS, session_notes=notes, fs=spec['fs'], paced=spec.get('paced', 'host'),
                rails=rails, measured_rate_hz=rates, calib=cal_meta, calib_skip_ms=PG.CALIB_SKIP_MS,
                n_chunks=len(chunks), n_calib_chunks=len(cal_chunks), noise_floor=floors, sigma=sigma,
                k_grid=PG.K_GRID, offsets_u1_minus_u2=offsets(groups, rails))
    return chunks, cal_chunks, list(SESSIONS), sigma, meta, spec


# Drivers
def run_pressure(sensor, a):
    PP.SENSOR = sensor
    PP.CHUNKS, PP.CALIB_CHUNKS, PP.BLOCKS, PP.DP_FLOOR, meta = xload_pressure(sensor)
    with open(os.path.join(XOUT, f'prelim_{sensor}_meta.json'), 'w') as f:
        json.dump(meta, f, indent=1, default=str)
    calibs = a.calibs.split(',') if a.calibs else PP.CALIBS
    tasks = []
    for cfg in PP.configs(PP.DP_FLOOR):
        if a.configs and cfg[0] not in a.configs.split(','):
            continue
        for calib in calibs:
            tasks += [(cfg, 'train', [b]) for b in PP.BLOCKS] if calib == 'train' else [(cfg, calib, PP.BLOCKS)]
    out = os.path.join(XOUT, f'prelim_{sensor}.jsonl')
    done = {json.loads(l)['task'] for l in open(out)} if os.path.exists(out) else set()
    tasks = [t for t in tasks if f'{t[0][0]}|{t[1]}|{"+".join(t[2])}' not in done]
    print(f"{sensor}: sessions={PP.BLOCKS} chunks={len(PP.CHUNKS)} calib chunks={len(PP.CALIB_CHUNKS)} "
          f"Δ_P floor={PP.DP_FLOOR}; {len(tasks)} tasks ({len(done)} done)", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context('fork')) as ex, open(out, 'a') as fout:
        for fut in as_completed([ex.submit(PP.run_task, t) for t in tasks]):
            for r in fut.result():
                fout.write(json.dumps(r) + '\n')
            fout.flush()
    print(f"{sensor}: done in {time.time() - t0:.0f}s", flush=True)


def run_generic(model, a):
    PG.load = xload_generic
    PG.OUT_DIR = XOUT
    args = argparse.Namespace(until=None, blocks=None, guard_min=0, configs=a.configs, calibs=a.calibs,
                              workers=a.workers)
    PG.run_model(model, PG.MODELS[model], args)


def self_check(model):
    """prelim_generic's own block-out path, unpatched, for one model into a temporary folder; its
    rows must equal the stored prelim_<model>.jsonl (same keys, same numbers)."""
    key = ['task', 'fold', 'attack', 'featset', 'M']
    cols = ['acc', 'rec0', 'rec1', 'n_test', 'n_correct', 'n_train']
    ref = pd.read_json(os.path.join(HERE, f'prelim_{model}.jsonl'), lines=True)
    with tempfile.TemporaryDirectory() as tmp:
        PG.OUT_DIR = tmp
        args = argparse.Namespace(until=CUTOFF_22OCT, blocks=4, guard_min=PG.GUARD_MS / 60000, configs=None,
                                  calibs=None, workers=14)
        here = pd.read_json(PG.run_model(model, PG.MODELS[model], args), lines=True)
    PG.OUT_DIR = HERE
    for d in (here, ref):
        if 'skipped' in d:
            d.drop(d.index[d.skipped.eq(True)], inplace=True)
    m = here.merge(ref, on=key, suffixes=('', '_ref'))
    bad = [(c, int((~((m[c] == m[f'{c}_ref']) | (m[c].isna() & m[f'{c}_ref'].isna()))).sum()))
           for c in cols if c in m and f'{c}_ref' in m]
    bad = [b for b in bad if b[1]]
    ok = len(m) == len(here) == len(ref) and not bad
    print(f"self-check {model}: {len(m)} rows matched of {len(here)} here / {len(ref)} stored; "
          f"mismatches: {bad or 'none'} -> {'OK' if ok else 'FAILED'}", flush=True)
    return ok


def main():
    global SESSIONS, SPAN_H
    ap = argparse.ArgumentParser()
    ap.add_argument('models', nargs='*', default=PRESSURE + list(PG.MODELS))
    ap.add_argument('--sessions', default='s01,s02')
    ap.add_argument('--workers', type=int, default=14)
    ap.add_argument('--configs', help='comma list of config names (default: all)')
    ap.add_argument('--calibs', help='comma list of calibrations (default: all available)')
    ap.add_argument('--span-h', type=float, help='use only the first H hours of each session (memory cap)')
    ap.add_argument('--self-check', action='store_true')
    ap.add_argument('--load-only', action='store_true', help='load and report sizes, run nothing')
    a = ap.parse_args()
    PG.R.load_published('LPS22HB')
    PP.P = PG.P = PG.R.P
    if a.self_check:
        sys.exit(0 if all(self_check(m) for m in a.models) else 1)
    SESSIONS, SPAN_H = a.sessions.split(','), a.span_h
    os.makedirs(XOUT, exist_ok=True)
    for model in a.models:
        if a.load_only:
            res = xload_pressure(model) if model in PRESSURE else xload_generic(model, PG.MODELS[model])
            n = sum(len(c['ts']) for c in res[0])
            print(f'{model}: {len(res[0])} chunks, {n:,} samples', flush=True)
            continue
        if model in PRESSURE:
            run_pressure(model, a)
        else:
            run_generic(model, a)


if __name__ == '__main__':
    main()
