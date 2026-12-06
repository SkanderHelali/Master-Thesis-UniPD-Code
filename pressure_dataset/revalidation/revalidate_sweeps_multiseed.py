#!/usr/bin/env python3
"""
revalidate_sweeps_multiseed.py: is the sweet spot a property of the sensor
or of one random split?

Every 448-cell sweep in pressure_dataset/sweeps/ (BMP280, MS5607, LPS22HB) reports ONE
random-forest accuracy per grid cell, from ONE stratified random split with ONE RF seed
(SEED=2107491). The sweet spot is then the argmin over that surface. With ~3,300 test
windows the standard error of a single cell is ~0.85 pp, so the argmin of a 224-cell
surface is a noisy statistic, and "Δ_T = 0.25 °C on all three sensors" is a claim about
three argmins.

This script re-runs the full grid for one sensor and, per cell:

  * extracts features ONCE, exactly as the sweep module does (it imports that module
    and calls its own win_feats_opt / wavelet_notch_naive / RAW_CHUNKS);
  * control: the sweep's split + RF seed, must reproduce the sweep CSV cell;
  * N_SEEDS further (split seed, RF seed) pairs → mean / std / min / max accuracy;
  * leave-one-session-out (GroupKFold over recording sessions: 7 / 4 / 2) → mean / std;
  * effective accuracy max(a, 1-a) and per-class recall for every fit;
  * the fraction of windows per device whose temperature (or pressure) channel is
    CONSTANT after the defense — a "degenerate window" has no usable features and any
    device asymmetry in that fraction is itself a fingerprint of drift rate, not noise.

Results are appended one JSON line per cell to <sensor>_multiseed.jsonl so a partial run
is usable and the job is resumable (already-done cells are skipped).

Usage:
    python revalidate_sweeps_multiseed.py BMP280  [--workers 10] [--seeds 8]
    python revalidate_sweeps_multiseed.py MS5607
    python revalidate_sweeps_multiseed.py LPS22HB
"""
import os
import sys
import json
import time
import argparse
import importlib.util
import warnings
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed

warnings.filterwarnings('ignore')
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GroupKFold
from sklearn.metrics import accuracy_score, recall_score

REPO_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
DATA_ROOT = os.environ.get('THESIS_DATA_ROOT', os.path.join(REPO_DIR, 'data'))
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

PUBLISHED = {
    'BMP280': (os.path.join(REPO_DIR, 'pressure_dataset', 'sweeps',
                            'sweep_quantization_extended.py'),
               os.path.join(REPO_DIR, 'pressure_dataset', 'sweeps',
                            'extended_sweep_results.csv')),
    'MS5607': (os.path.join(REPO_DIR, 'pressure_dataset', 'sweeps', 'sweep_ms5607_extended.py'),
               os.path.join(REPO_DIR, 'pressure_dataset', 'sweeps', 'ms5607_extended_sweep_results.csv')),
    'LPS22HB': (os.path.join(REPO_DIR, 'pressure_dataset', 'sweeps', 'sweep_lps22hb_extended.py'),
                os.path.join(REPO_DIR, 'pressure_dataset', 'sweeps', 'lps22hb_extended_sweep_results.csv')),
}

# Same grid as every extended sweep
TEMP_STEPS = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30]
PRESS_STEPS = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 15.0]

SENSOR = None
P = None          # the imported sweep module
PUB_DF = None     # the sweep results CSV
N_SEEDS = 8


def load_published(sensor):
    global P, PUB_DF, SENSOR
    SENSOR = sensor
    script, csv = PUBLISHED[sensor]
    print(f"Importing published module {os.path.relpath(script, REPO_DIR)} ...", flush=True)
    spec = importlib.util.spec_from_file_location("published_sweep", script)
    P = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(P)
    PUB_DF = pd.read_csv(csv)
    sessions = sorted({ch['label'] for ch in P.RAW_CHUNKS})
    print(f"  SEED={P.SEED} WS={P.WS} SS={P.SS} chunks={len(P.RAW_CHUNKS)} sessions={sessions}",
          flush=True)


def build_features(temp_step, press_step, defense_type):
    """Identical to the sweeps' evaluate_step feature loop, plus session/device bookkeeping."""
    feats, labels, groups = [], [], []
    tot = 0
    sae_t = sae_p = sse_t = sse_p = 0.0
    const_t = {1: 0, 2: 0}
    const_p = {1: 0, 2: 0}
    n_dev = {1: 0, 2: 0}

    for ch in P.RAW_CHUNKS:
        t_raw = ch['temperature_C']
        p_raw = ch['pressure_Pa']
        if defense_type == 'standalone':
            t_proc = np.round(t_raw / temp_step) * temp_step
            p_proc = np.round(p_raw / press_step) * press_step
        else:
            mu_t = np.mean(t_raw)
            t_proc = np.round((P.wavelet_notch_naive(t_raw - mu_t, 'db4', 4) + mu_t) / temp_step) * temp_step
            mu_p = np.mean(p_raw)
            p_proc = np.round((P.wavelet_notch_naive(p_raw - mu_p, 'db4', 4) + mu_p) / press_step) * press_step

        tot += len(t_raw)
        e_t, e_p = t_proc - t_raw, p_proc - p_raw
        sae_t += np.sum(np.abs(e_t)); sae_p += np.sum(np.abs(e_p))
        sse_t += np.sum(e_t ** 2);    sse_p += np.sum(e_p ** 2)

        sid = int(ch['sensor_id'])
        for i in range(0, len(t_raw) - P.WS, P.SS):
            wp = p_proc[i:i + P.WS] - np.mean(p_proc[i:i + P.WS])
            wt = t_proc[i:i + P.WS] - np.mean(t_proc[i:i + P.WS])
            combined = {}
            for k, v in P.win_feats_opt(wp).items(): combined[f'p_{k}'] = v
            for k, v in P.win_feats_opt(wt).items(): combined[f't_{k}'] = v
            feats.append(combined)
            labels.append(sid - 1)
            groups.append(ch['label'])
            n_dev[sid] += 1
            if np.ptp(wt) == 0: const_t[sid] += 1
            if np.ptp(wp) == 0: const_p[sid] += 1

    X = pd.DataFrame(feats).fillna(0)
    utility = dict(temp_mae=sae_t / tot, press_mae=sae_p / tot,
                   temp_mse=sse_t / tot, press_mse=sse_p / tot)
    degenerate = {f'const_t_frac_dev{d}': const_t[d] / max(1, n_dev[d]) for d in (1, 2)}
    degenerate.update({f'const_p_frac_dev{d}': const_p[d] / max(1, n_dev[d]) for d in (1, 2)})
    return X, np.array(labels), np.array(groups), utility, degenerate


def fit_eval(X_tr, y_tr, X_te, y_te, seed):
    clf = RandomForestClassifier(n_estimators=100, min_samples_leaf=2, random_state=seed, n_jobs=1)
    clf.fit(X_tr, y_tr)
    pred = clf.predict(X_te)
    acc = accuracy_score(y_te, pred)
    rec = recall_score(y_te, pred, average=None, labels=[0, 1], zero_division=0)
    return float(acc), float(rec[0]), float(rec[1])


def evaluate_cell(args):
    temp_step, press_step, defense_type = args
    t0 = time.time()
    X, y, groups, utility, degenerate = build_features(temp_step, press_step, defense_type)
    out = dict(sensor=SENSOR, temp_step=temp_step, press_step=press_step,
               defense_type=defense_type, n_windows=int(len(y)), **utility, **degenerate)

    # control: exactly the sweep protocol
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=P.SEED)
    acc, r0, r1 = fit_eval(X_tr, y_tr, X_te, y_te, P.SEED)
    out['acc_control'] = acc; out['rec0_control'] = r0; out['rec1_control'] = r1
    pub = PUB_DF[(np.isclose(PUB_DF.temp_step, temp_step)) & (np.isclose(PUB_DF.press_step, press_step))
                 & (PUB_DF.defense_type == defense_type)]
    out['acc_published'] = float(pub.rf_accuracy.iloc[0]) if len(pub) else float('nan')
    out['control_matches_published'] = bool(len(pub) and abs(acc - out['acc_published']) < 1e-9)

    # multi-seed random stratified splits (split seed and RF seed varied together)
    accs, r0s, r1s = [], [], []
    for k in range(1, N_SEEDS + 1):
        s = P.SEED + 7919 * k
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=s)
        a, q0, q1 = fit_eval(X_tr, y_tr, X_te, y_te, s)
        accs.append(a); r0s.append(q0); r1s.append(q1)
    accs = np.array(accs)
    out['seed_accs'] = accs.tolist()
    out['acc_seed_mean'] = float(accs.mean()); out['acc_seed_std'] = float(accs.std(ddof=1))
    out['acc_seed_min'] = float(accs.min()); out['acc_seed_max'] = float(accs.max())
    out['eff_seed_mean'] = float(np.mean(np.maximum(accs, 1 - accs)))
    out['rec0_seed_mean'] = float(np.mean(r0s)); out['rec1_seed_mean'] = float(np.mean(r1s))

    # leave-one-session-out
    sessions = np.unique(groups)
    if len(sessions) >= 2:
        gkf = GroupKFold(n_splits=len(sessions))
        lso, lso_r0, lso_r1, lso_names = [], [], [], []
        for a_idx, b_idx in gkf.split(X, y, groups):
            acc_f, q0, q1 = fit_eval(X.iloc[a_idx], y[a_idx], X.iloc[b_idx], y[b_idx], P.SEED)
            lso.append(acc_f); lso_r0.append(q0); lso_r1.append(q1)
            lso_names.append(str(np.unique(groups[b_idx])[0]))
        lso = np.array(lso)
        out['lso_accs'] = lso.tolist(); out['lso_sessions'] = lso_names
        out['acc_lso_mean'] = float(lso.mean()); out['acc_lso_std'] = float(lso.std(ddof=1)) if len(lso) > 1 else 0.0
        out['eff_lso_mean'] = float(np.mean(np.maximum(lso, 1 - lso)))
        out['rec0_lso_mean'] = float(np.mean(lso_r0)); out['rec1_lso_mean'] = float(np.mean(lso_r1))
    out['seconds'] = time.time() - t0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('sensor', choices=list(PUBLISHED))
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--seeds', type=int, default=8)
    a = ap.parse_args()
    global N_SEEDS
    N_SEEDS = a.seeds

    load_published(a.sensor)
    out_path = os.path.join(OUT_DIR, f'{a.sensor}_multiseed.jsonl')
    done = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done.add((round(r['temp_step'], 4), round(r['press_step'], 4), r['defense_type']))
                except Exception:
                    pass
    tasks = [(dt, dp, d) for dt in TEMP_STEPS for dp in PRESS_STEPS for d in ('wnn_hybrid', 'standalone')
             if (round(dt, 4), round(dp, 4), d) not in done]
    print(f"{a.sensor}: {len(tasks)} cells to run ({len(done)} already done), "
          f"{N_SEEDS} seeds + LSO each, {a.workers} workers", flush=True)

    t0 = time.time()
    n_ok = 0
    ctx = mp.get_context('fork')   # workers inherit P.RAW_CHUNKS; Python 3.14 defaults to forkserver
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=ctx) as ex, open(out_path, 'a') as fout:
        futs = {ex.submit(evaluate_cell, t): t for t in tasks}
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            fout.write(json.dumps(r) + '\n'); fout.flush()
            n_ok += r['control_matches_published']
            if i % 10 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)} cells  ({time.time() - t0:.0f}s)  "
                      f"last: {r['defense_type']} dT={r['temp_step']} dP={r['press_step']} "
                      f"ctrl={r['acc_control']:.4f} pub={r['acc_published']:.4f} "
                      f"seeds={r['acc_seed_mean']:.4f}±{r['acc_seed_std']:.4f} "
                      f"lso={r.get('acc_lso_mean', float('nan')):.4f}  "
                      f"[control reproduced {n_ok}/{i}]", flush=True)
    print(f"Done {a.sensor} in {time.time() - t0:.0f}s → {out_path}", flush=True)


if __name__ == '__main__':
    main()
