#!/usr/bin/env python3
"""
swap_eval.py: the position-swap evaluation, does each fingerprint follow the device or the slot?

On 2026-10-24 the 15 non-pressure models were swapped (unit 2 into slot A); the three
pressure pairs were not. s01 and s02 are before the swap, s03_swapped after it. Labels stay UNITS
throughout (the CSV `label` is the unit, `slot` the position), so a classifier trained before the swap
and tested after it reads, in RAW accuracy against the unit labels:

    ≈ 100 %  the fingerprint follows the device      ≈ 0 %  it follows the slot      ≈ 50 %  neither

Effective accuracy max(acc, 1 − acc) reads both ends as 100 % and hides the answer; it is kept beside
the raw number only for the defended configs, where the question is whether the defence still holds.

Same pipelines as cross_session.py, unchanged (`prelim_pressure.run_task`,
`prelim_generic.run_task`, their configs, defence, features, adversaries, calibrations and lattice
rounding), loaded through cross_session's two loaders. Only module state is set here:

* sessions s01 (to cross_session's cutoff), s02 (from 16:28), s03_swapped from its start + 30 min
  (`S03_WINDOW`; no copy ran during it, nobody at the rig);
* `calibseg` = calib_20261024 (after the swap, first 30 min dropped as always), not calib_20261019b;
* the test folds are chosen per mode instead of "every session in turn" (`MODES`):
    primary   labels s01, s02, s03_swapped; test s03_swapped only. Training = s01 + s02; calib `train` =
              the mean of the s01 and s02 offsets (apx offset_constants over the two training sessions,
              the xsess convention). The folds s01 and s02 are NOT run: with three labels they would train
              on a mix of pre- and post-swap data.
    reverse   labels pre (s01 + s02) / post (s03); test pre only: train on s03, test on s01 + s02 pooled.
    identity  s01, s02 with calib_20261019b, every fold: the xsess run itself, for the self-check.
* every chunk's slot is asserted against the slot_map of its run's run.json, and the swap record
  (`check_swap_record`) against the expected one: 15 models swapped, pressure not.

s04_swapped: the second session after the swap, same slot map as
s03. Its window (`S04_WINDOWS`) runs from its start + 30 min to the power cut: the second run (14:53:10 →
15:08:18, after the cut) lies inside its own 30-min settling and is left out. An SSH poll from the laptop
heated the Pi, and with it slot A, for about a day; `clean` leaves out its three hot stretches
(the hours whose mean CPU temperature was above every hour of s02 and s03, 10-27 13:00 → 10-28 02:00 and
10-28 08:00 → 23:00, plus the poll's last 6 min on 10-29, which the band does not see), `all` keeps them.
On a `clean` load every remaining hour is checked against that band (`check_cpu_band`). Three more modes:
    primary04      labels s01, s02, s04_swapped; test s04 (clean): primary with s04 in place of s03.
    primary04_all  the same with every hour of s04.
    postx          s03_swapped ↔ s04_swapped (clean), both folds, calib_20261024: the swapped layout's own
                   leave-one-session-out, what identity is before the swap.
Two cross-swap modes: each fold pairs one session before the swap with one after, so training sees
every unit in both slots. This is an UPPER BOUND on the chip's share, not a measurement of it: with two layouts the
period (before / after) fixes the layout, so a classifier that can tell the periods apart can learn "slot A before,
slot B after = unit 1" from the slot alone. period_control.py measures how much of each cross number that allows.
A cross number at chance is clean (the confound can only add).
    cross          s01+s03 ↔ s02+s04 (clean), both folds.
    cross_b        s01+s04 ↔ s02+s03 (clean), both folds: the other pairing.
A chip-paced model's window length follows the mean rate pooled over the mode's sessions, so primary04's can
differ from primary's by a few samples; the rate is read over the whole first run of s04, hot hours included,
as each session's always was (cross_session).

What each calibration measures here (the verdict uses the first two):
  shape features (demeaned windows) are blind to an offset, so any calibration gives the same test;
  level features with calib `none` keep each unit's offset in training and test: same sign after the
  swap → ≈ 100 %, flipped sign → ≈ 0 %;
  calib `train` subtracts the pre-swap offset by unit label: a device-bound offset is removed in s03
  too (→ chance on level), a slot-bound one comes back doubled with the sign flipped (→ below 50 %);
  calib `calibseg` uses the post-swap segment's offset on all sessions, so it removes a slot-bound offset
  from s03 and adds it twice to s01/s02: it says little about device against slot.

Pooled over the three sessions, as cross_session pools over two: the noise floor σ (the QT step unit),
the value lattice and, for chip-paced models, the mean rate that sets the window length.

Usage:  python swap_eval.py [MODEL ...] [--mode primary|reverse|primary04|primary04_all|postx|cross|cross_b] [--workers 14]
                           [--configs ...] [--calibs ...]
        python swap_eval.py --self-check BMP280 LTR390 [--configs ...]   (identity mode against xsess/)
        python swap_eval.py --check-record
Output: swap/<mode>/prelim_<MODEL>.jsonl + swap/<mode>/prelim_<MODEL>_meta.json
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
import campaign_eval as E                    # noqa: E402
import cross_session as X                    # noqa: E402
import prelim_pressure as PP                 # noqa: E402
import prelim_generic as PG                  # noqa: E402
from sensorlog.report import session_runs    # noqa: E402  (campaign_data puts the acquisition directory on the path)

SWAP_OUT = os.path.join(HERE, 'swap')
PRESSURE = list(X.PRESSURE)
SWAPPED = sorted(m for m in PG.MODELS)                     # the 15 non-pressure models
S03 = 's03_swapped'
S03_STARTED = '2026-10-24T19:50:30.852Z'                   # run.json `started` of run 20261024-195030
SETTLE = pd.Timedelta(minutes=30)                          # the s02 settling rule
S03_WINDOW = dict(start=(pd.Timestamp(S03_STARTED) + SETTLE).isoformat().replace('+00:00', 'Z'), end=None,
                  why='s03 start + 30 min (the s02 rule); no copy during s03, nobody at the rig')
S04 = 's04_swapped'
S04_STARTED = '2026-10-26T20:12:03.620Z'                   # run.json `started` of run 20261026-201203
S04_RESUMED = '2026-10-29T14:53:10.004Z'                   # run.json `started` of run 20261029-145310 (after the cut)
S04_HOT = [('2026-10-27T13:00:00Z', '2026-10-28T02:00:00Z'),   # hourly mean CPU above the s02/s03 band
           ('2026-10-28T08:00:00Z', '2026-10-28T23:00:00Z'),
           ('2026-10-29T07:58:00Z', '2026-10-29T08:04:00Z')]   # the poll's last block, by its logins
CPU_BAND_C = 65.58666666666666       # the hottest hourly mean CPU temperature of s02 and s03 (s02, 10-24 00:00 UTC)
_S04_START = (pd.Timestamp(S04_STARTED) + SETTLE).isoformat().replace('+00:00', 'Z')
S04_WINDOWS = {
    'clean': dict(start=_S04_START, end=S04_RESUMED, exclude=[list(x) for x in S04_HOT],
                  why='s04 start + 30 min to the power cut; the hot stretches left out'),
    'all': dict(start=_S04_START, end=S04_RESUMED,
                why='s04 start + 30 min to the power cut; every hour, the hot ones included'),
}
CALIB_PRE, CALIB_POST = 'calib_20261019b', 'calib_20261024'
PRE = ['s01', 's02']
MODES = {
    'primary': dict(sessions=PRE + [S03], groups=None, test=[S03], calib=CALIB_POST),
    'reverse': dict(sessions=PRE + [S03], groups={'s01': 'pre', 's02': 'pre', S03: 'post'}, test=['pre'],
                    calib=CALIB_POST),
    'identity': dict(sessions=PRE, groups=None, test=PRE, calib=CALIB_PRE),
    'primary04': dict(sessions=PRE + [S04], groups=None, test=[S04], calib=CALIB_POST, s04='clean'),
    'primary04_all': dict(sessions=PRE + [S04], groups=None, test=[S04], calib=CALIB_POST, s04='all'),
    'postx': dict(sessions=[S03, S04], groups=None, test=[S03, S04], calib=CALIB_POST, s04='clean'),
    'cross': dict(sessions=PRE + [S03, S04], groups={'s01': 's01+s03', S03: 's01+s03', 's02': 's02+s04',
                                                     S04: 's02+s04'}, test=['s01+s03', 's02+s04'],
                  calib=CALIB_POST, s04='clean'),
    'cross_b': dict(sessions=PRE + [S03, S04], groups={'s01': 's01+s04', S04: 's01+s04', 's02': 's02+s03',
                                                       S03: 's02+s03'}, test=['s01+s04', 's02+s03'],
                    calib=CALIB_POST, s04='clean'),
}
P_CONFIGS = ['clean', 'hyb_0.25', 'hyb_0.35']              # clean and the fixed defences
G_CONFIGS = ['clean', 'hyb_k16']
KEY = ['config', 'calib', 'fold', 'attack', 'featset', 'M']
CMP = ['acc', 'rec0', 'rec1', 'n_test', 'n_correct', 'n_train']


# The swap record and the slots
def run_meta(session_dir):
    """{run: run.json} for every run of a session, in start order."""
    return {r['run']: json.load(open(os.path.join(session_dir, r['run'], 'run.json'))) for r in session_runs(session_dir)}


def slot_of(slot_map, model, unit):
    """The slot a unit sits in, from a run.json slot_map {model: {slot: unit}}."""
    inv = {int(u): s for s, u in slot_map[model].items()}
    return inv[int(unit)]


def check_slots(model, chunks, maps):
    """Every chunk's slot must be the one its run's slot_map gives its unit. maps: {label: {run: run.json}}.
    Returns {label: {unit: slot}}."""
    seen = {}
    for c in chunks:
        exp = slot_of(maps[c['label']][c['run']]['slot_map'], model, c['sensor_id'])
        assert c['slot'] == exp, f"{model}: unit {c['sensor_id']} in {c['label']}/{c['run']} reads slot {c['slot']}, run.json says {exp}"
        prev = seen.setdefault(c['label'], {}).setdefault(int(c['sensor_id']), exp)
        assert prev == exp, f'{model}: unit {c["sensor_id"]} changes slot within {c["label"]}'
    return seen


def check_swap_record(raw=X.RAW, swapped=tuple(SWAPPED), pressure=tuple(PRESSURE)):
    """Before the swap every model has unit 1 in A; in calib_20261024, s03 and s04 (every run) the swapped ones
    have unit 2 in A and the pressure pairs unit 1; calib_20261024's swapped_since_last_run names exactly the
    swapped models. A session with no run is refused, not passed."""
    pre, post = {'A': 1, 'B': 2}, {'A': 2, 'B': 1}
    for s in PRE + [CALIB_PRE, CALIB_POST, S03, S04]:
        assert run_meta(os.path.join(raw, s)), f'{s}: no run in {raw}'
    for s in PRE + [CALIB_PRE]:
        for run, m in run_meta(os.path.join(raw, s)).items():
            for model in list(swapped) + list(pressure):
                assert m['slot_map'][model] == pre, f'{s}/{run} {model}: {m["slot_map"][model]}'
    for s in (CALIB_POST, S03, S04):
        for run, m in run_meta(os.path.join(raw, s)).items():
            for model in swapped:
                assert m['slot_map'][model] == post, f'{s}/{run} {model}: {m["slot_map"][model]}'
            for model in pressure:
                assert m['slot_map'][model] == pre, f'{s}/{run} {model}: {m["slot_map"][model]}'
    (cal,) = run_meta(os.path.join(raw, CALIB_POST)).values()
    assert sorted(cal['swapped_since_last_run']) == sorted(swapped), sorted(cal['swapped_since_last_run'])
    return True


# s04's hot hours
def cpu_hourly(session_dir, start_ms=None, end_ms=None, exclude=()):
    """{UTC hour start in ms: mean CPU temperature °C} from a session's SYSTEM status rows, over
    start_ms <= ts < end_ms outside the excluded [a, b) stretches."""
    frames = []
    for r in session_runs(session_dir):
        for p in C.model_parts(os.path.join(session_dir, r['run']), 'SYSTEM'):
            d = pd.read_csv(p, usecols=['ts', 'rail', 'measurement', 'event'])
            frames.append(d[(d['event'] == 'status') & (d['rail'] == 'cpu_temperature_C')])
    if not frames:
        return {}
    d = pd.concat(frames, ignore_index=True)
    ts = d['ts'].to_numpy(dtype=np.int64)
    keep = ~X.in_intervals(ts, exclude)
    if start_ms is not None:
        keep &= ts >= start_ms
    if end_ms is not None:
        keep &= ts < end_ms
    v = pd.Series(d['measurement'].to_numpy(dtype=float)[keep])
    return {int(h): float(m) for h, m in v.groupby(ts[keep] // 3_600_000 * 3_600_000).mean().items()}


def check_cpu_band(session_dir, window, band=CPU_BAND_C):
    """Every hour of a session window, its excluded stretches left out, must have a mean CPU temperature at
    or below `band`. Returns dict(hours, max_C, band_C)."""
    ex = [(X.to_ms(a), X.to_ms(b)) for a, b in window.get('exclude', ())]
    h = cpu_hourly(session_dir, X.to_ms(window.get('start')), X.to_ms(window.get('end')), ex)
    assert h, f'{session_dir}: no CPU temperature in the window'
    hot = {pd.Timestamp(k, unit='ms', tz='UTC').isoformat(): round(v, 2) for k, v in h.items() if v > band}
    assert not hot, f'{os.path.basename(session_dir)}: hours above the {band:.2f} °C band: {hot}'
    return dict(hours=len(h), max_C=max(h.values()), band_C=band)


# State for one mode
def configure(mode):
    """cross_session's module state for a mode. WINDOWS is changed in place: its functions bind it as a default."""
    md = MODES[mode]
    X.WINDOWS[S03] = dict(S03_WINDOW)
    X.WINDOWS[S04] = dict(S04_WINDOWS[md.get('s04', 'clean')])
    X.SESSIONS, X.SPAN_H, X.CALIB = list(md['sessions']), None, md['calib']
    return md


def relabel(chunks, groups):
    """Chunk labels session → group (in place); the groups in first-seen order of `groups`."""
    for c in chunks:
        c['label'] = groups[c['label']]
    return list(dict.fromkeys(groups.values()))


def finish_load(model, chunks, cal_chunks, blocks, meta, md):
    """The slot checks, the relabelling of the mode, and what the meta adds."""
    maps = {s: run_meta(os.path.join(X.RAW, s)) for s in md['sessions']}
    slots = check_slots(model, chunks, maps)
    slots['calib'] = check_slots(model, cal_chunks, {'calib': run_meta(os.path.join(X.RAW, md['calib']))})['calib'] \
        if cal_chunks else None
    if md['groups']:
        blocks = relabel(chunks, md['groups'])
        rails = meta.get('rails') or PP.RAILS
        meta['group_offsets_u1_minus_u2'] = X.offsets([(g, [c for c in chunks if c['label'] == g]) for g in blocks], rails)
    meta.update(swap_mode=dict(md), slots=slots, s03_window=dict(S03_WINDOW), calib_session=md['calib'], blocks=blocks)
    if S04 in md['sessions']:
        w = X.WINDOWS[S04]
        meta.update(s04_window=dict(w),
                    s04_cpu_band=check_cpu_band(os.path.join(X.RAW, S04), w) if w.get('exclude') else None)
    return blocks


def load_pressure(sensor, md):
    chunks, cal_chunks, blocks, dp, meta = X.xload_pressure(sensor)
    blocks = finish_load(sensor, chunks, cal_chunks, blocks, meta, md)
    return chunks, cal_chunks, blocks, dp, meta


def load_generic(model, md):
    chunks, cal_chunks, blocks, sigma, meta, spec = X.xload_generic(model, PG.MODELS[model])
    blocks = finish_load(model, chunks, cal_chunks, blocks, meta, md)
    return chunks, cal_chunks, blocks, sigma, meta, spec


# Tasks
def build_tasks(cfgs, calibs, test):
    """`train` gets one task per test fold (its constants exclude only that fold); the others one task over all."""
    tasks = []
    for cfg in cfgs:
        for calib in calibs:
            tasks += [(cfg, 'train', [f]) for f in test] if calib == 'train' else [(cfg, calib, list(test))]
    return tasks


def task_key(t):
    return f'{t[0][0]}|{t[1]}|{"+".join(t[2])}'


def pending(tasks, out_path):
    done = {json.loads(l)['task'] for l in open(out_path)} if os.path.exists(out_path) else set()
    return [t for t in tasks if task_key(t) not in done], len(done)


def run_pool(fn, tasks, out_path, workers):
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('fork')) as ex, open(out_path, 'a') as fout:
        for fut in as_completed([ex.submit(fn, t) for t in tasks]):
            for r in fut.result():
                fout.write(json.dumps(r) + '\n')
            fout.flush()


def write_meta(out_dir, model, meta):
    with open(os.path.join(out_dir, f'prelim_{model}_meta.json'), 'w') as f:
        json.dump(meta, f, indent=1, default=str)


def run_pressure(sensor, mode, out_dir, cfg_names, calibs, workers):
    md = configure(mode)
    PP.SENSOR = sensor
    PP.CHUNKS, PP.CALIB_CHUNKS, PP.BLOCKS, PP.DP_FLOOR, meta = load_pressure(sensor, md)
    write_meta(out_dir, sensor, meta)
    cfgs = [c for c in PP.configs(PP.DP_FLOOR) if cfg_names is None or c[0] in cfg_names]
    out = os.path.join(out_dir, f'prelim_{sensor}.jsonl')
    tasks, n_done = pending(build_tasks(cfgs, calibs or PP.CALIBS, md['test']), out)
    print(f"{sensor} [{mode}]: labels={PP.BLOCKS} test={md['test']} chunks={len(PP.CHUNKS)} calib chunks="
          f"{len(PP.CALIB_CHUNKS)} Δ_P floor={PP.DP_FLOOR}; {len(tasks)} tasks ({n_done} done)", flush=True)
    t0 = time.time()
    run_pool(PP.run_task, tasks, out, workers)
    print(f"{sensor}: done in {time.time() - t0:.0f}s", flush=True)
    return out


def run_generic(model, mode, out_dir, cfg_names, calibs, workers):
    """prelim_generic.run_model's set-up, with this mode's loader and test folds."""
    md = configure(mode)
    PG.CHUNKS, PG.CALIB_CHUNKS, PG.BLOCKS, PG.SIGMA, meta, spec = load_generic(model, md)
    PG.MODEL, PG.SPEC = model, spec
    PG.RES = {r: PG.lattice_step(PG.CHUNKS + PG.CALIB_CHUNKS, r) for r in spec['rails']}
    PG.WS = E.window_length(spec['fs']); PG.SS = PG.WS // 2
    PG.FEAT = E.bind_features(PG.P, PG.WS, spec['fs'])
    PG.LAYOUT = E.layout(spec['rails'])
    meta.update(ws=PG.WS, ss=PG.SS, control_press_step=None, lattice=PG.RES)
    write_meta(out_dir, model, meta)
    have = ['none', 'calibseg', 'train'] if PG.CALIB_CHUNKS else ['none', 'train']
    calibs = [c for c in have if calibs is None or c in calibs]
    out = os.path.join(out_dir, f'prelim_{model}.jsonl')
    tasks, n_done = pending(build_tasks(PG.configs(None, cfg_names), calibs, md['test']), out)
    print(f"{model} [{mode}]: fs={spec['fs']:.3f} WS={PG.WS} labels={PG.BLOCKS} test={md['test']} chunks="
          f"{len(PG.CHUNKS)} calib chunks={len(PG.CALIB_CHUNKS)}; {len(tasks)} tasks ({n_done} done)", flush=True)
    t0 = time.time()
    run_pool(PG.run_task, tasks, out, workers)
    print(f"{model}: done in {time.time() - t0:.0f}s", flush=True)
    return out


def run(model, mode, out_dir, cfg_names=None, calibs=None, workers=14):
    os.makedirs(out_dir, exist_ok=True)
    fn = run_pressure if model in PRESSURE else run_generic
    return fn(model, mode, out_dir, cfg_names, calibs, workers)


# Self-check: identity mode must reproduce the stored xsess rows
def compare_rows(here, ref, key=KEY, cols=CMP):
    """(matched, n_here, n_ref_on_those_configs, [(column, mismatches)]); skipped rows are left out."""
    here, ref = here.copy(), ref.copy()
    for d in (here, ref):
        if 'skipped' in d:
            d.drop(d.index[d.skipped.eq(True)], inplace=True)
    ref = ref[ref.config.isin(set(here.config)) & ref.calib.isin(set(here.calib))]
    m = here.merge(ref, on=key, suffixes=('', '_ref'))
    bad = []
    for c in cols:
        if c in m and f'{c}_ref' in m:
            a, b = m[c].to_numpy(dtype=float), m[f'{c}_ref'].to_numpy(dtype=float)
            n = int((~((a == b) | (np.isnan(a) & np.isnan(b)))).sum())
            if n:
                bad.append((c, n))
    return len(m), len(here), len(ref), bad


def self_check(model, cfg_names, workers):
    """Identity mode on the configs given and the calibrations the xsess run had (its chip-paced runs had no
    calibseg) into a temporary folder; every row must equal the stored xsess/prelim_<model>.jsonl's."""
    ref = pd.read_json(os.path.join(X.XOUT, f'prelim_{model}.jsonl'), lines=True)
    with tempfile.TemporaryDirectory() as tmp:
        here = pd.read_json(run(model, 'identity', tmp, cfg_names, sorted(set(ref.calib)), workers), lines=True)
    n, nh, nr, bad = compare_rows(here, ref)
    ok = n == nh == nr and not bad
    print(f"self-check {model}: {n} rows matched of {nh} here / {nr} in xsess on these configs; mismatches: "
          f"{bad or 'none'} -> {'OK' if ok else 'FAILED'}", flush=True)
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('models', nargs='*', default=PRESSURE + SWAPPED)
    ap.add_argument('--mode', default='primary', choices=[m for m in MODES if m != 'identity'])
    ap.add_argument('--workers', type=int, default=14)
    ap.add_argument('--configs', help='comma list of config names (default: clean and the fixed defences)')
    ap.add_argument('--calibs', help='comma list of calibrations (default: none, calibseg, train)')
    ap.add_argument('--self-check', action='store_true')
    ap.add_argument('--check-record', action='store_true')
    a = ap.parse_args(argv)
    if a.check_record:
        print('swap record OK:', check_swap_record())
        return 0
    PG.R.load_published('LPS22HB')
    PP.P = PG.P = PG.R.P
    calibs = a.calibs.split(',') if a.calibs else None
    if a.self_check:
        ok = [self_check(m, a.configs.split(',') if a.configs else (P_CONFIGS if m in PRESSURE else G_CONFIGS),
                         a.workers) for m in a.models]
        return 0 if all(ok) else 1
    check_swap_record()
    for m in a.models:
        cfgs = a.configs.split(',') if a.configs else (P_CONFIGS if m in PRESSURE else G_CONFIGS)
        run(m, a.mode, os.path.join(SWAP_OUT, a.mode), cfgs, calibs, a.workers)
    return 0


if __name__ == '__main__':  # pragma: no cover
    sys.exit(main())
