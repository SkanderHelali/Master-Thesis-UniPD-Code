#!/usr/bin/env python3
"""
campaign_data.py: the multi-sensor dataset's session folders, read for analysis

A session folder is what `sensorlog` leaves on the Pi and what is copied to `raw/` here:
`<session>/<run>/<MODEL>_pNNNN.csv.gz` (both units of a model, one part per hour) plus each run's
`run.json`. This module turns one model of one session into per-unit sample arrays and then into
the chunk dicts `apx_pipeline.py` expects, and nothing else: no features, no defence, no model.

Field names, because they collide with those of the pressure dataset:
* in the session CSV, `label` is the UNIT (1 or 2) and `slot` the position (A or B);
* in an `apx_pipeline` chunk, `label` is the SESSION (or block) and `sensor_id` the unit.
`to_chunks` maps one onto the other explicitly; nothing else here uses either name loosely.

A sample is the set of rows one acquisition wrote: same unit, same run, same `mcu_millis` (the
host's monotonic clock in ns at the read, unique per read; it restarts at each boot, so the run is
part of the key). Samples missing one of the requested rails are dropped and counted.

The part-file order and the run list come from the logger's own `sensorlog.report`, so a plain
`.csv` left next to its `.csv.gz` by an interrupted compression is handled the way the logger does.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO_DIR, 'acquisition'))
from sensorlog.report import part_files, session_runs  # noqa: E402

CHUNK_GAP_MS = 30000          # a gap over 30 s starts a new contiguous chunk
USECOLS = ['ts', 'sensor', 'label', 'measurement', 'rail', 'event', 'mcu_millis', 'slot']
DTYPES = {'ts': 'int64', 'sensor': 'string', 'label': 'int64', 'measurement': 'float64',
          'rail': 'string', 'event': 'string', 'mcu_millis': 'int64', 'slot': 'string'}


# Reading
def model_parts(run_dir, model):
    """The parts of one model in one run, in part order."""
    return [p for p in part_files(run_dir) if os.path.basename(p).startswith(model + '_p')]


def read_model(session_dir, model, rails, events=('sample',)):
    """Rows of one model across every run of a session (runs in start order, parts in order),
    restricted to the given events and rails. Adds the column `run`."""
    frames = []
    for r in session_runs(session_dir):
        for path in model_parts(os.path.join(session_dir, r['run']), model):
            d = pd.read_csv(path, usecols=USECOLS, dtype=DTYPES)
            d = d[d['event'].isin(events) & d['rail'].isin(rails)]
            frames.append(d.assign(run=r['run']))
    if not frames:
        return pd.DataFrame({c: pd.Series(dtype=t) for c, t in {**DTYPES, 'run': 'string'}.items()})
    return pd.concat(frames, ignore_index=True)


def model_frames(session_dir, model, rails, until_ms=None, flags=(), drop=()):
    """`unit_frames` of a whole session built part by part, for models too large for one DataFrame
    (an accelerometer is ≈ 140 M sample rows in 65 h). Rows at or after `until_ms` are left out.
    `flags` are `burst` rails to count per unit (e.g. fifo_overrun); a sample whose acquisition
    carries one of the `drop` flags (same unit, run and mcu_millis, e.g. MSA311 `repeat`) is left
    out, and those are counted too. A sample whose rows straddle a part boundary drops as partial in both parts and is
    counted in `dropped`. Returns (frames, dropped, flag_counts {flag: {unit: n}})."""
    parts_by_unit, dropped = {}, {}
    counted = list(dict.fromkeys(list(flags) + list(drop)))
    counts = {f: {} for f in counted}
    for r in session_runs(session_dir):
        for path in model_parts(os.path.join(session_dir, r['run']), model):
            d = pd.read_csv(path, usecols=USECOLS, dtype={**DTYPES, 'sensor': 'category', 'rail': 'category',
                                                         'event': 'category', 'slot': 'category'})
            if until_ms is not None:
                d = d[d['ts'] < until_ms]
            fl = d[(d['event'] == 'burst') & d['rail'].isin(counted)]
            for f in counted:
                for u, n in fl[fl['rail'] == f].groupby('label').size().items():
                    counts[f][int(u)] = counts[f].get(int(u), 0) + int(n)
            d = d[(d['event'] == 'sample') & d['rail'].isin(rails)]
            bad = fl[fl['rail'].isin(drop)]
            if len(bad):
                key = pd.MultiIndex.from_frame(bad[['label', 'mcu_millis']])
                d = d[~pd.MultiIndex.from_frame(d[['label', 'mcu_millis']]).isin(key)]
            d = d.assign(run=r['run'], slot=d['slot'].astype('string'))
            frames, dr = unit_frames(d, rails)
            for u, f in frames.items():
                parts_by_unit.setdefault(u, []).append(f)
            for u, n in dr.items():
                dropped[u] = dropped.get(u, 0) + n
    frames = {u: pd.concat(fs, ignore_index=True).sort_values(['ts', 'mcu_millis'], kind='stable').reset_index(drop=True)
              for u, fs in parts_by_unit.items()}
    return frames, dropped, counts


def unit_frames(rows, rails):
    """{unit: DataFrame} with one row per sample (columns ts, run, slot and one per rail), in time
    order, plus {unit: number of samples dropped for a missing rail}. Two samples of one unit that
    share a stamp (a FIFO burst's reconstructed time colliding with the previous burst's: twice in
    65 h on ADXL343) are both kept, in file order."""
    frames, dropped = {}, {}
    for unit, g in rows.groupby('label'):
        g = g.assign(seq=g.groupby(['run', 'mcu_millis', 'rail'], observed=True).cumcount())
        key = ['run', 'mcu_millis', 'seq']
        wide = g.set_index(key + ['rail'])['measurement'].unstack('rail')
        wide = wide.reindex(columns=list(rails))
        head = g.groupby(key, sort=False)[['ts', 'slot']].first()
        wide = head.join(wide)
        complete = wide[list(rails)].notna().all(axis=1)
        dropped[int(unit)] = int((~complete).sum())
        wide = wide[complete].reset_index().sort_values(['ts', 'mcu_millis', 'seq'], kind='stable')
        frames[int(unit)] = wide.drop(columns='seq').reset_index(drop=True)
    return frames, dropped


# Splitting
def make_blocks(t_start, t_end, k, guard_ms=0):
    """k equal chronological blocks over [t_start, t_end) as (name, start, end) in ms; the inner
    edges are pulled in by guard_ms on each side, so a test block never abuts its training data."""
    edges = np.linspace(t_start, t_end, k + 1)
    out = []
    for i in range(k):
        a = edges[i] + (guard_ms if i > 0 else 0)
        b = edges[i + 1] - (guard_ms if i < k - 1 else 0)
        out.append((f'b{i + 1}', float(a), float(b)))
    return out


def to_chunks(frames, rails, label, blocks=None, gap_ms=CHUNK_GAP_MS, skip_ms=0):
    """apx_pipeline chunk dicts: {'label': session or block name, 'sensor_id': unit, 'slot', 'run',
    'ts', <rail>: array}. A chunk ends at a ts gap over gap_ms, at a run change and at a block edge.
    Samples outside every block (the guard bands) and the first skip_ms of the recording (per unit)
    are left out."""
    out = []
    for unit, f in sorted(frames.items()):
        ts = f['ts'].to_numpy()
        runs = f['run'].to_numpy()
        keep = ts >= ts[0] + skip_ms if len(ts) else np.zeros(0, bool)
        segs = [(label, keep)] if blocks is None else \
            [(name, keep & (ts >= a) & (ts < b)) for name, a, b in blocks]
        for name, m in segs:
            idx = np.flatnonzero(m)
            if not len(idx):
                continue
            t, r = ts[idx], runs[idx]
            cut = np.flatnonzero((np.diff(t) > gap_ms) | (r[1:] != r[:-1])) + 1
            for piece in np.split(idx, cut):
                c = {'label': name, 'sensor_id': unit, 'slot': str(f['slot'].iloc[piece[0]]),
                     'run': str(runs[piece[0]]), 'ts': ts[piece]}
                for rail in rails:
                    c[rail] = f[rail].to_numpy(dtype=float)[piece]
                out.append(c)
    return out


# Descriptions
def inventory(frames, gap_factor=3.0):
    """Per unit: samples, span (h), median step (ms) and rate (Hz), gaps over gap_factor × the
    median step, and the longest step (s)."""
    out = {}
    for unit, f in sorted(frames.items()):
        ts = f['ts'].to_numpy()
        d = np.diff(ts)
        med = float(np.median(d)) if len(d) else float('nan')
        out[unit] = dict(samples=int(len(ts)),
                         span_h=float((ts[-1] - ts[0]) / 3.6e6) if len(ts) else 0.0,
                         median_step_ms=med, rate_hz=1000.0 / med if len(d) and med > 0 else float('nan'),
                         gaps=int(np.sum(d > gap_factor * med)) if len(d) else 0,
                         longest_step_s=float(d.max() / 1000.0) if len(d) else 0.0,
                         slots=sorted(map(str, f['slot'].unique())))
    return out


def noise_floor(chunks, rail, unit):
    """The empirical noise floor of one unit's rail from first differences within chunks:
    (std, robust 1.4826·MAD) of the differences, each divided by √2 (white noise ⇒ σ)."""
    d = np.concatenate([np.diff(c[rail]) for c in chunks if c['sensor_id'] == unit] or [np.zeros(0)])
    if len(d) == 0:
        return float('nan'), float('nan')
    mad = float(np.median(np.abs(d - np.median(d))))
    return float(np.std(d) / np.sqrt(2)), float(1.4826 * mad / np.sqrt(2))


def align_nearest(t1, t2, tol):
    """Index pairs (i, j) matching each sorted t1[i] to the nearest sorted t2[j] within tol, one
    to one (a t2 claimed twice keeps its first claimant): the two units' windows, compared side by
    side when their counts differ."""
    t1, t2 = np.asarray(t1, float), np.asarray(t2, float)
    if not len(t1) or not len(t2):
        return np.zeros(0, int), np.zeros(0, int)
    j = np.searchsorted(t2, t1)
    lo, hi = np.clip(j - 1, 0, len(t2) - 1), np.clip(j, 0, len(t2) - 1)
    j = np.where(np.abs(t2[lo] - t1) <= np.abs(t2[hi] - t1), lo, hi)
    i = np.flatnonzero(np.abs(t2[j] - t1) <= tol)
    j = j[i]
    first = np.sort(np.unique(j, return_index=True)[1])
    return i[first], j[first]
