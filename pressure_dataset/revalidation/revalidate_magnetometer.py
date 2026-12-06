#!/usr/bin/env python3
"""
revalidate_magnetometer.py: does the 4.0 μT operating point survive more data and other splits?

The magnetometer sweep (pressure_dataset/sweeps/sweep_magnetometer.py: standalone QT 4.0 μT
→ 47.66 % raw / 52.34 % effective; hybrid 5.0 μT → 53.47 %) trains on the first 5 h of the
training pool and tests on the first 5 h of the 15 h holdout: one split, one seed.
A required-data analysis of the same 4.0 μT defence (a result file with no generating script)
reads 58–62 % once the adversary trains on ≥ 10 h.

This script imports the sweep module (its chunk loader, feature extractor, filters and
constants) and evaluates, for raw / standalone / hybrid at 3.0, 4.0 and 5.0 μT:

  * 4 chronological holdout blocks (the record split into quarters by duration), each held out
    in turn, with the adversary trained on 5 h and on 30 h drawn chronologically from the rest;
  * effective accuracy and per-class recall for every fit.

Features are extracted once per (config, chunk) and reused across folds and training sizes.
"""
import os
import sys
import time
import json
import importlib.util
import warnings
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

warnings.filterwarnings('ignore')
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score

REPO_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
DATA_ROOT = os.environ.get('THESIS_DATA_ROOT', os.path.join(REPO_DIR, 'data'))
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "published_mag", os.path.join(REPO_DIR, 'pressure_dataset', 'sweeps', 'sweep_magnetometer.py'))
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)      # RAW_CHUNKS (loaded at import), extract_features_for_chunks, FS, WS, SS, SEED

CONFIGS = [(0.01, 'raw')] + [(s, d) for s in (3.0, 4.0, 5.0) for d in ('standalone', 'hybrid')]
TRAIN_HOURS = [5.0, 30.0]
N_FOLDS = 4


def chunk_hours(ch):
    return len(ch['mag1_x']) / (M.FS * 3600.0)


def featurise_config(cfg):
    step, defense = cfg
    t0 = time.time()
    per_chunk = []
    for ci, ch in enumerate(M.RAW_CHUNKS):
        X, y = M.extract_features_for_chunks([ch], step, defense)
        per_chunk.append((ci, X.values.astype(np.float32), y.astype(np.int8), list(X.columns)))
    print(f"  featurised {defense}@{step}: {sum(len(p[2]) for p in per_chunk)} windows in {time.time() - t0:.0f}s", flush=True)
    return cfg, per_chunk


def main():
    t0 = time.time()
    hours = np.array([chunk_hours(c) for c in M.RAW_CHUNKS])
    cum = np.cumsum(hours)
    total = cum[-1]
    print(f"{len(M.RAW_CHUNKS)} chunks, {total:.1f} h total", flush=True)
    # chronological quarters by duration
    edges = [0] + [int(np.searchsorted(cum, total * q / N_FOLDS)) + 1 for q in range(1, N_FOLDS)] + [len(hours)]
    folds = [(edges[k], edges[k + 1]) for k in range(N_FOLDS)]
    print("holdout blocks (chunk ranges):", folds, flush=True)

    ctx = mp.get_context('fork')
    with ProcessPoolExecutor(max_workers=len(CONFIGS), mp_context=ctx) as ex:
        feats = dict(ex.map(featurise_config, CONFIGS))

    rows = []
    for cfg in CONFIGS:
        step, defense = cfg
        per_chunk = feats[cfg]
        for k, (lo, hi) in enumerate(folds):
            test_idx = list(range(lo, hi))
            pool_idx = [i for i in range(len(hours)) if i < lo or i >= hi]
            X_te = np.concatenate([per_chunk[i][1] for i in test_idx]); y_te = np.concatenate([per_chunk[i][2] for i in test_idx])
            for H in TRAIN_HOURS:
                # chronological slice of H hours from the pool (windows are ordered within chunks)
                need = H * 3600.0 * M.FS / M.SS          # windows per sensor ≈ samples / stride
                Xs, ys, got = [], [], 0.0
                for i in pool_idx:
                    Xi, yi = per_chunk[i][1], per_chunk[i][2]
                    n_per_sensor = len(yi) // 2
                    take = int(min(n_per_sensor, need - got))
                    if take < 4:
                        break
                    # extract_features_for_chunks emits sensor 0 windows then sensor 1 windows per chunk
                    Xs.append(Xi[:take]); ys.append(yi[:take]); Xs.append(Xi[n_per_sensor:n_per_sensor + take]); ys.append(yi[n_per_sensor:n_per_sensor + take])
                    got += take
                    if got >= need:
                        break
                X_tr = np.concatenate(Xs); y_tr = np.concatenate(ys)
                clf = RandomForestClassifier(n_estimators=100, min_samples_leaf=2, random_state=M.SEED, n_jobs=4)
                clf.fit(X_tr, y_tr)
                pred = clf.predict(X_te)
                acc = accuracy_score(y_te, pred)
                rec = recall_score(y_te, pred, average=None, labels=[0, 1], zero_division=0)
                rows.append(dict(step=step, defense=defense, fold=k, train_hours=H, n_train=len(y_tr), n_test=len(y_te),
                                 acc=acc, eff=max(acc, 1 - acc), rec0=rec[0], rec1=rec[1]))
                print(f"  {defense:10s} {step:4.2f} μT fold {k} H={H:4.0f}h  n_tr={len(y_tr):6d} n_te={len(y_te):6d} "
                      f"acc={acc:.4f} eff={max(acc, 1 - acc):.4f} rec=({rec[0]:.2f},{rec[1]:.2f}) [{time.time() - t0:.0f}s]", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, 'magnetometer_revalidation.csv'), index=False)
    pd.set_option('display.width', 220)
    g = df.groupby(['defense', 'step', 'train_hours']).agg(eff_mean=('eff', 'mean'), eff_std=('eff', 'std'),
                                                          acc_mean=('acc', 'mean'), acc_min=('acc', 'min'), acc_max=('acc', 'max'),
                                                          rec0=('rec0', 'mean'), rec1=('rec1', 'mean')).reset_index()
    print("\n=== effective accuracy over 4 chronological holdout blocks ===")
    print(g.round(4).to_string(index=False))
    print(f"\nTotal {time.time() - t0:.0f}s")


if __name__ == '__main__':
    main()
