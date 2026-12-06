#!/usr/bin/env python3
"""
calibrated_pipeline.py: no adversary-side demeaning, the offsets are the defence's problem

The sweeps in pressure_dataset/sweeps/ demean each window on the ADVERSARY side before
classification. That removes the units' static offset (BMP280 0.6 °C / 64 Pa,
MS5607 2.7 °C / 45 Pa, LPS22HB 1.2 °C / 2–4 Pa) from the evaluation: the static part of the
fingerprint (model x = F + n) is never shown to the classifier.

This experiment moves offset handling to where it can actually happen — inside the defence,
as a per-unit calibration constant — and then gives the adversary the absolute level.

  calibration modes (constants come from the training sessions of each fold only)
    none           the stream as logged (what a deployment without calibration ships)
    offset         one-time offset vs the pair midpoint, estimated on the training sessions
    linear         one-time offset + gain (alignment-free, rank-paired quantiles) on the same
    session_start  recalibration from the first N minutes of every session (those minutes are
                   excluded from evaluation, as they are a thermal transient)

  defences on the calibrated stream       clean · standalone QT · WNN+QT at Δ_T ∈ {0.25, 0.35,
                                          0.50, 1.00} °C, Δ_P at the sweep's value
  adversary (RF, leave-one-session-out)   shape features (win_feats_opt on the
                                          flat-guarded demeaned window) · level features
                                          (mean/median/min/max/first/last/slope) · both
  persistent observer                     feature averaging over M ∈ {4, 16, 64} windows
                                          scattered through the recording
  simultaneous-comparison adversary       windows of the two units aligned by index in the
                                          held-out session: fraction at identical level, and
                                          the effective accuracy of "who is higher"
  utility                                 MAE of the defended stream vs the CALIBRATED raw
                                          stream (a calibration is a correction, not a loss)

Control: config hyb_0.25 / calib none / shape features is the sweep pipeline (at a
dyadic step the flat guard is a no-op); its per-session accuracies must equal the multiseed
run's `lso_accs` list for that cell exactly. Checked at the end, stored in the summary.

Everything sensor-specific is imported from the sweep module through
revalidate_sweeps_multiseed (RAW_CHUNKS, win_feats_opt, wavelet_notch_naive, WS, SS, SEED).

Usage:  python calibrated_pipeline.py BMP280 [--workers 12] [--start-min 10] [--quick]
Output: <sensor>_calibrated.jsonl (one row per config/calib/fold/adversary), <sensor>_calibrated_summary.json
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
sys.path.insert(0, OUT_DIR)
import revalidate_sweeps_multiseed as R
import apx_pipeline as A

PUB_DP = {'BMP280': 3.0, 'MS5607': 4.0, 'LPS22HB': 2.0}
FS = 5.0
CALIBS = ['none', 'offset', 'linear', 'session_start']
M_PERSIST = [4, 16, 64]
PERSIST_FEATSETS = ['shape', 'both']

SENSOR = None
SESSIONS = None
START_SAMPLES = None
QUICK = False


def configs(sensor):
    dp = PUB_DP[sensor]
    c = [('clean', False, None, None),
         ('qt_0.25', False, 0.25, dp),
         ('hyb_0.25', True, 0.25, dp),
         ('hyb_0.35', True, 0.35, dp),
         ('hyb_0.50', True, 0.50, dp),
         ('hyb_1.00', True, 1.00, dp)]
    return c[:3] if QUICK else c


# One task = one calibrated+defended stream, evaluated on one or more folds
def build_stream(cfg, calib, fold):
    """Returns per-window feature frame + meta, the utility, and the per-session offsets."""
    P = R.P
    name, wnn, dT, dP = cfg
    train_sessions = [s for s in SESSIONS if s != fold] if fold is not None else list(SESSIONS)
    if calib == 'none':
        const_of = lambda s: None
        const_info = None
    elif calib == 'offset':
        c = A.offset_constants(P.RAW_CHUNKS, train_sessions)
        const_of = lambda s: c
        const_info = {ch: {u: c[ch][u] for u in (1, 2)} for ch in c}
    elif calib == 'linear':
        c = A.quantile_linear_constants(P.RAW_CHUNKS, train_sessions)
        const_of = lambda s: c
        const_info = {ch: {u: c[ch][u] for u in (1, 2)} for ch in c}
    elif calib == 'session_start':
        cs = {s: A.session_start_constants(P.RAW_CHUNKS, s, START_SAMPLES) for s in SESSIONS}
        const_of = lambda s: cs[s]
        const_info = {s: {ch: {u: cs[s][ch][u] for u in (1, 2)} for ch in cs[s]} for s in cs}
    else:
        raise ValueError(calib)

    feats, meta, unguarded = [], [], []
    tot = 0; sae_t = sae_p = 0.0
    sums = {}   # (session, unit) -> [sum_raw_t, sum_cal_t, sum_raw_p, sum_cal_p, n]
    seen_first = set()
    for ci, ch in enumerate(P.RAW_CHUNKS):
        u = int(ch['sensor_id']); s = ch['label']
        t_raw = np.asarray(ch['temperature_C'], float); p_raw = np.asarray(ch['pressure_Pa'], float)
        if calib == 'session_start' and (s, u) not in seen_first:
            seen_first.add((s, u))
            t_raw = t_raw[START_SAMPLES:]; p_raw = p_raw[START_SAMPLES:]
            if len(t_raw) <= P.WS:
                continue
        const = const_of(s)
        t_cal = A.apply_calibration(t_raw, u, 'temperature_C', const)
        p_cal = A.apply_calibration(p_raw, u, 'pressure_Pa', const)
        t_def = A.wnn_qt(t_cal, dT, P.wavelet_notch_naive, wnn=wnn)
        p_def = A.wnn_qt(p_cal, dP, P.wavelet_notch_naive, wnn=wnn)
        tot += len(t_cal)
        sae_t += float(np.sum(np.abs(t_def - t_cal))); sae_p += float(np.sum(np.abs(p_def - p_cal)))
        acc = sums.setdefault((s, u), [0.0, 0.0, 0.0, 0.0, 0])
        acc[0] += float(np.sum(t_raw)); acc[1] += float(np.sum(t_cal))
        acc[2] += float(np.sum(p_raw)); acc[3] += float(np.sum(p_cal)); acc[4] += len(t_raw)
        for j, i in enumerate(A.window_starts(len(t_def), P.WS, P.SS)):
            wt = t_def[i:i + P.WS]; wp = p_def[i:i + P.WS]
            feats.append(A.window_features(wt, wp, P.win_feats_opt, guard=True))
            meta.append((ci, u - 1, s, j))
            if name == 'hyb_0.25' and calib == 'none':
                f2 = {}
                for k, v in P.win_feats_opt(wp - np.mean(wp)).items(): f2[f'p_{k}'] = v
                for k, v in P.win_feats_opt(wt - np.mean(wt)).items(): f2[f't_{k}'] = v
                unguarded.append(f2)
    X = pd.DataFrame(feats).fillna(0)
    meta = pd.DataFrame(meta, columns=['chunk', 'device', 'session', 'idx'])
    Xu = pd.DataFrame(unguarded).fillna(0) if unguarded else None
    offsets = {}
    for s in SESSIONS:
        a, b = sums.get((s, 1)), sums.get((s, 2))
        if a and b:
            offsets[s] = dict(raw_off_T=a[0] / a[4] - b[0] / b[4], cal_off_T=a[1] / a[4] - b[1] / b[4],
                              raw_off_P=a[2] / a[4] - b[2] / b[4], cal_off_P=a[3] / a[4] - b[3] / b[4])
    utility = dict(temp_mae=sae_t / tot, press_mae=sae_p / tot)
    return X, meta, Xu, utility, offsets, const_info


def run_task(args):
    cfg, calib, folds = args
    t0 = time.time()
    P = R.P
    name, wnn, dT, dP = cfg
    X, meta, Xu, utility, offsets, const_info = build_stream(cfg, calib, folds[0] if len(folds) == 1 else None)
    views = A.feature_columns(list(X.columns))
    Xv = {k: X[v].values for k, v in views.items()}
    base = dict(sensor=SENSOR, config=name, wnn=wnn, temp_step=dT, press_step=dP, calib=calib,
                task=f'{name}|{calib}|{"+".join(folds)}', **utility)
    rows = []
    for fold in folds:
        te = (meta.session == fold).values; tr = ~te
        y = meta.device.values
        fb = dict(base, fold=fold, n_train=int(tr.sum()), n_windows_test=int(te.sum()),
                  **offsets.get(fold, {}),
                  const=json.dumps(const_info[fold] if calib == 'session_start' else const_info))
        if te.sum() == 0 or len(np.unique(y[te])) < 2:
            continue
        # per-window adversaries
        for fs, Xf in Xv.items():
            r = A.fit_eval(Xf[tr], y[tr], Xf[te], y[te], P.SEED)
            rows.append(dict(fb, featset=fs, attack='per_window', M=1, **r))
        if Xu is not None:
            r = A.fit_eval(Xu.values[tr], y[tr], Xu.values[te], y[te], P.SEED)
            rows.append(dict(fb, featset='shape', attack='per_window_unguarded', M=1, **r))
        # persistent observer
        for fs in PERSIST_FEATSETS:
            for M in M_PERSIST:
                rng = np.random.RandomState(P.SEED + 101 * M + sum(map(ord, name)) + len(calib))
                Xg, yg, gg = A.random_group_average(Xv[fs], meta, M, rng)
                teg = gg == fold; trg = ~teg
                if teg.sum() < 10 or len(np.unique(yg[teg])) < 2:
                    continue
                r = A.fit_eval(Xg[trg], yg[trg], Xg[teg], yg[teg], P.SEED)
                rows.append(dict(fb, featset=fs, attack='persist', M=M, n_train=int(trg.sum()), **r))
        # simultaneous-comparison adversary on the held-out session
        m1 = meta[(meta.session == fold) & (meta.device == 0)].index.values
        m2 = meta[(meta.session == fold) & (meta.device == 1)].index.values
        dT_ = A.paired_level_diagnostic(X.loc[m1, 'tL_mean'].values, X.loc[m2, 'tL_mean'].values)
        dP_ = A.paired_level_diagnostic(X.loc[m1, 'pL_mean'].values, X.loc[m2, 'pL_mean'].values)
        rows.append(dict(fb, featset='level', attack='paired_level', M=1,
                         **{f'T_{k}': v for k, v in dT_.items()}, **{f'P_{k}': v for k, v in dP_.items()}))
    print(f"  done {base['task']:40s} {len(rows):3d} rows  {time.time() - t0:5.0f}s", flush=True)
    return rows


def main():
    global SENSOR, SESSIONS, START_SAMPLES, QUICK
    ap = argparse.ArgumentParser()
    ap.add_argument('sensor', choices=list(PUB_DP))
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--start-min', type=float, default=10.0)
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    QUICK = a.quick
    R.load_published(a.sensor)
    SENSOR = a.sensor
    SESSIONS = sorted({ch['label'] for ch in R.P.RAW_CHUNKS})
    START_SAMPLES = int(a.start_min * 60 * FS)

    tasks = []
    for cfg in configs(a.sensor):
        tasks.append((cfg, 'none', SESSIONS))
        tasks.append((cfg, 'session_start', SESSIONS))
        for calib in ('offset', 'linear'):
            for s in SESSIONS:
                tasks.append((cfg, calib, [s]))
    out_path = os.path.join(OUT_DIR, f'{a.sensor}_calibrated{"_quick" if QUICK else ""}.jsonl')
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path):
            try: done.add(json.loads(line)['task'])
            except Exception: pass
    tasks = [t for t in tasks if f'{t[0][0]}|{t[1]}|{"+".join(t[2])}' not in done]
    print(f"{a.sensor}: sessions={SESSIONS}, {len(tasks)} tasks ({len(done)} done), {a.workers} workers", flush=True)

    t0 = time.time()
    ctx = mp.get_context('fork')
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=ctx) as ex, open(out_path, 'a') as fout:
        futs = [ex.submit(run_task, t) for t in tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            for r in fut.result():
                fout.write(json.dumps(r) + '\n')
            fout.flush()
    print(f"all tasks done in {time.time() - t0:.0f}s", flush=True)

    # control: sweep pipeline reproduced per session
    df = pd.read_json(out_path, lines=True)
    ctrl = df[(df.config == 'hyb_0.25') & (df.calib == 'none') & (df.featset == 'shape') & (df.attack == 'per_window')]
    ctrl_u = df[(df.config == 'hyb_0.25') & (df.calib == 'none') & (df.attack == 'per_window_unguarded')]
    ms = None
    for line in open(os.path.join(OUT_DIR, f'{a.sensor}_multiseed.jsonl')):
        r = json.loads(line)
        if r['defense_type'] == 'wnn_hybrid' and abs(r['temp_step'] - 0.25) < 1e-9 and abs(r['press_step'] - PUB_DP[a.sensor]) < 1e-9:
            ms = dict(zip(r['lso_sessions'], r['lso_accs']))
    summary = dict(sensor=a.sensor, sessions=SESSIONS, start_samples=START_SAMPLES,
                   control=[], control_ok=None)
    if ms is not None:
        ok = True
        for _, r in ctrl.iterrows():
            ref = ms.get(r.fold); d = abs(r.acc - ref) if ref is not None else float('nan')
            u = ctrl_u[ctrl_u.fold == r.fold].acc
            summary['control'].append(dict(fold=r.fold, acc_here=r.acc, acc_multiseed_lso=ref, diff=d,
                                           acc_unguarded=float(u.iloc[0]) if len(u) else None))
            ok = ok and d < 1e-9
        summary['control_ok'] = bool(ok)
        print(f"control (hyb_0.25, no calibration, shape features) reproduces multiseed LSO per session: {ok}")
        for c in summary['control']:
            print(f"   {c['fold']:12s} here={c['acc_here']:.6f} multiseed={c['acc_multiseed_lso']:.6f} "
                  f"unguarded={c['acc_unguarded']}")
    with open(os.path.join(OUT_DIR, f'{a.sensor}_calibrated_summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)


if __name__ == '__main__':
    main()
