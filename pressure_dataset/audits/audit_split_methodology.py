#!/usr/bin/env python3
"""
audit_split_methodology.py: does the BMP280 sweet spot survive honest splitting?

The sweeps in pressure_dataset/sweeps/ evaluate the adversary with

    train_test_split(df_feat, y, test_size=0.2, stratify=y, random_state=SEED)

i.e. a RANDOM stratified split over windows that overlap by 50% (WS=256, SS=128).
Consecutive windows share 128 raw samples, so a window in the test set is half-composed
of samples the classifier already saw in training. analyze_required_data.py shows the
effect can be large for small training sets (BMP280 @ 1h: internal CV 94.6% vs
chronological holdout 62.0%).

This script re-evaluates a handful of operating points under three split regimes:

  1. random_stratified  - the sweeps' split (control, must reproduce the sweep CSV)
  2. chronological      - within each contiguous chunk, first 80% of windows train,
                          last 20% test. Kills overlap leakage; keeps sessions mixed.
  3. leave_session_out  - GroupKFold over the 7 recording sessions, mean accuracy.
                          The realistic adversary: trained on some sessions, attacking
                          a session it has never seen.

Regime 2 isolates overlap leakage. Regime 3 additionally measures whether the
fingerprint generalises across time/environment, which is what a deployer actually
faces. They answer different questions; both are reported.

The feature extraction, filtering and RF configuration are imported from
sweep_quantization_extended.py rather than reimplemented, so the only difference between
the `random_stratified` column and the sweep CSV is plumbing. If that column does not
reproduce the sweep numbers, this script is wrong, not the sweep.

Also reports EFFECTIVE adversary accuracy max(acc, 1-acc): a classifier stuck at 40%
on a binary task is not a defended sensor, it is a leaking sensor whose output the
adversary inverts. Privacy is |acc - 0.5| ≈ 0, not acc ≈ 0.
"""
import os
import sys
import time
import json
import importlib.util
import warnings
warnings.filterwarnings('ignore')

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GroupKFold
from sklearn.metrics import accuracy_score
from concurrent.futures import ProcessPoolExecutor

REPO_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
DATA_ROOT = os.environ.get('THESIS_DATA_ROOT', os.path.join(REPO_DIR, 'data'))
PUBLISHED = os.path.join(REPO_DIR, 'pressure_dataset', 'sweeps',
                         'sweep_quantization_extended.py')
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# Import the sweep module. Executing it caches RAW_CHUNKS (7 sessions, both
# sensor units) and provides win_feats_opt / wavelet_notch_naive / constants.
print("Importing published BMP280 sweep module (this loads ~150 MB of CSVs)...", flush=True)
_spec = importlib.util.spec_from_file_location("published_sweep", PUBLISHED)
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)
print(f"Imported. SEED={P.SEED} WS={P.WS} SS={P.SS} chunks={len(P.RAW_CHUNKS)}", flush=True)


def build_features(temp_step, press_step, defense_type):
    """Replicates the sweep's feature loop, additionally tracking session + time order.

    Returns (X, y, groups, order, utility) where `order` is the window's index within
    its own chunk (so a chronological split is possible) and `groups` is the session.
    """
    feats, labels, groups, order = [], [], [], []
    tot = 0
    sae_t = sae_p = sse_t = sse_p = 0.0

    for ch in P.RAW_CHUNKS:
        t_raw = ch['temperature_C']
        p_raw = ch['pressure_Pa']

        if defense_type == 'standalone':
            t_proc = np.round(t_raw / temp_step) * temp_step
            p_proc = np.round(p_raw / press_step) * press_step
        else:  # wnn_hybrid
            mu_t = np.mean(t_raw)
            t_proc = np.round((P.wavelet_notch_naive(t_raw - mu_t, 'db4', 4) + mu_t) / temp_step) * temp_step
            mu_p = np.mean(p_raw)
            p_proc = np.round((P.wavelet_notch_naive(p_raw - mu_p, 'db4', 4) + mu_p) / press_step) * press_step

        tot += len(t_raw)
        e_t, e_p = t_proc - t_raw, p_proc - p_raw
        sae_t += np.sum(np.abs(e_t)); sae_p += np.sum(np.abs(e_p))
        sse_t += np.sum(e_t ** 2);    sse_p += np.sum(e_p ** 2)

        n_win = 0
        for i in range(0, len(t_raw) - P.WS, P.SS):
            wp = p_proc[i:i+P.WS] - np.mean(p_proc[i:i+P.WS])
            wt = t_proc[i:i+P.WS] - np.mean(t_proc[i:i+P.WS])
            combined = {}
            for k, v in P.win_feats_opt(wp).items(): combined[f'p_{k}'] = v
            for k, v in P.win_feats_opt(wt).items(): combined[f't_{k}'] = v
            feats.append(combined)
            labels.append(ch['sensor_id'] - 1)
            groups.append(ch['label'])
            order.append(n_win)
            n_win += 1
        # normalise position within chunk to [0,1) for the chronological split
        if n_win:
            for k in range(n_win):
                order[-n_win + k] = k / n_win

    X = pd.DataFrame(feats).fillna(0)
    utility = dict(temp_mae=sae_t/tot, press_mae=sae_p/tot,
                   temp_mse=sse_t/tot, press_mse=sse_p/tot)
    return X, np.array(labels), np.array(groups), np.array(order), utility


def _fit_acc(X_tr, y_tr, X_te, y_te):
    clf = RandomForestClassifier(n_estimators=100, min_samples_leaf=2,
                                 random_state=P.SEED, n_jobs=1)
    clf.fit(X_tr, y_tr)
    return accuracy_score(y_te, clf.predict(X_te))


def evaluate_all_splits(args):
    temp_step, press_step, defense_type = args
    t0 = time.time()
    X, y, groups, order, utility = build_features(temp_step, press_step, defense_type)

    out = dict(temp_step=temp_step, press_step=press_step, defense_type=defense_type,
               n_windows=len(y), **utility)

    # 1. random stratified split
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y,
                                              random_state=P.SEED)
    out['acc_random_stratified'] = _fit_acc(X_tr, y_tr, X_te, y_te)

    # 2. chronological within chunk (last 20% of each chunk held out)
    tr = order < 0.8
    out['acc_chronological'] = _fit_acc(X[tr], y[tr], X[~tr], y[~tr])

    # 3. leave-session-out, averaged over the 7 sessions
    gkf = GroupKFold(n_splits=len(np.unique(groups)))
    accs = [_fit_acc(X.iloc[a], y[a], X.iloc[b], y[b])
            for a, b in gkf.split(X, y, groups)]
    out['acc_leave_session_out'] = float(np.mean(accs))
    out['acc_leave_session_out_std'] = float(np.std(accs))

    for k in ['random_stratified', 'chronological', 'leave_session_out']:
        a = out[f'acc_{k}']
        out[f'eff_{k}'] = max(a, 1.0 - a)   # effective adversary accuracy

    out['seconds'] = time.time() - t0
    print(f"  done {defense_type:11s} dT={temp_step:.2f} dP={press_step:.1f} "
          f"rand={out['acc_random_stratified']:.4f} chrono={out['acc_chronological']:.4f} "
          f"lso={out['acc_leave_session_out']:.4f} ({out['seconds']:.0f}s)", flush=True)
    return out


def main():
    # (temp_step, press_step) points of interest
    configs = [
        (0.01, 1.0),   # finest grid cell — the sweep's de-facto "unfiltered" reference
        (0.10, 4.5),   # sweet spot of the first sweep
        (0.25, 3.0),   # extended-sweep BMP280 sweet spot
        (0.25, 15.0),  # most aggressive pressure step on the grid
    ]
    tasks = [(dt, dp, d) for dt, dp in configs for d in ('standalone', 'wnn_hybrid')]
    print(f"Evaluating {len(tasks)} configs x 3 split regimes...\n", flush=True)

    t0 = time.time()
    max_workers = max(1, min(len(tasks), (os.cpu_count() or 4) - 2))
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        results = list(ex.map(evaluate_all_splits, tasks))

    df = pd.DataFrame(results)
    out_csv = os.path.join(OUT_DIR, 'split_methodology_results.csv')
    df.to_csv(out_csv, index=False)
    print(f"\nTotal {time.time()-t0:.0f}s. Wrote {out_csv}", flush=True)

    pd.set_option('display.width', 200)
    print("\n" + "="*100)
    print("ADVERSARY ACCURACY BY SPLIT REGIME (BMP280)")
    print("="*100)
    print(df[['defense_type', 'temp_step', 'press_step', 'acc_random_stratified',
              'acc_chronological', 'acc_leave_session_out', 'acc_leave_session_out_std',
              'press_mae']].to_string(index=False))


if __name__ == '__main__':
    main()
