#!/usr/bin/env python3
"""
revalidate_six_config_nn.py: how much of the CNN / ResNet six-config table is epoch selection?

`pressure_dataset/six_config/train_adversary_hybrid.py::train_pytorch_model` (and its standalone-QT twin)
evaluates on the TEST split after every epoch and returns the maximum test accuracy seen.
There is no validation split. The RF column of the six-configuration table is clean; the CNN
and ResNet columns are max-over-epochs-on-test, i.e. optimistically selected.

This script rebuilds the six configurations exactly as in the six-config scripts (same files, same per-window
demean + unit-std normalisation, same stratified split with SEED), imports their model
classes, and trains each model with the same optimiser / schedule / early stopping, but
carves a validation split out of the 80 % training portion and records, per epoch, accuracy on
train, validation and test. It reports, per configuration and model, over 3 torch seeds:

    acc_test_at_best_val   — the honest number (epoch chosen on validation)
    acc_test_last          — no selection at all
    acc_test_max           — the six-config protocol (max over epochs on test)

The split is kept fixed so that only the selection rule and the seed vary.
Training runs on the GPU when one is available; the six-config runs were on the CPU.
"""
import os
import sys
import time
import json
import importlib.util
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split

REPO_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
DATA_ROOT = os.environ.get('THESIS_DATA_ROOT', os.path.join(REPO_DIR, 'data'))
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
MAY28 = os.path.join(REPO_DIR, 'pressure_dataset', 'six_config')

_spec = importlib.util.spec_from_file_location("published_28may", os.path.join(MAY28, 'train_adversary_hybrid.py'))
M28 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M28)       # SensorCNN, ResNet1D, load_csv, split_by_sensor_and_chunk, DATASETS, WS, SS, SEED

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEEDS = [M28.SEED, M28.SEED + 1, M28.SEED + 2]
PUBLISHED = {   # evaluation_summary_all_six.txt (RF, CNN, ResNet), in %
    'raw':             (81.10, 79.25, 82.28),
    'filt':            (77.40, 59.24, 61.15),
    'standalone_fine': (80.81, 78.40, 82.90),
    'hyb_fine':        (73.82, 73.88, 76.49),
    'standalone_coarse': (67.23, 70.50, 70.06),
    'hyb_coarse':      (61.36, 61.18, 61.95),
}


def windows_from_df(df_s):
    """Same windowing / normalisation as extract_windows_and_features, without the slow features."""
    out = []
    for _, ch in df_s.groupby('chunk_id'):
        if len(ch) < M28.WS:
            continue
        p_raw = ch['pressure_Pa'].values; t_raw = ch['temperature_C'].values
        for i in range(0, len(ch) - M28.WS, M28.SS):
            wp = p_raw[i:i + M28.WS] - np.mean(p_raw[i:i + M28.WS])
            wt = t_raw[i:i + M28.WS] - np.mean(t_raw[i:i + M28.WS])
            sp, st = np.std(wp), np.std(wt)
            out.append(np.stack([wp / (sp if sp > 1e-6 else 1.0), wt / (st if st > 1e-6 else 1.0)]))
    return out


def build_config_windows():
    """Returns {config: (X [n,2,W], y)} with the sensor-1-then-sensor-2 ordering."""
    dirs = {'raw': None, 'filt': M28.DATA_DIR_FILTERED, 'hyb_fine': M28.DATA_DIR_HYBRID,
            'hyb_coarse': M28.DATA_DIR_COARSE}
    s1 = {k: [] for k in list(dirs) + ['standalone_fine', 'standalone_coarse']}
    s2 = {k: [] for k in s1}
    for d, fn, label in M28.DATASETS:
        print(f"  windows: {label}", flush=True)
        for key, ddir in dirs.items():
            df = M28.load_csv(os.path.join(d if ddir is None else ddir, fn))
            sd = M28.split_by_sensor_and_chunk(df)
            s1[key].extend(windows_from_df(sd[1])); s2[key].extend(windows_from_df(sd[2]))
            if key == 'raw':   # standalone QT is quantisation of the raw file (train_adversary_standalone_qt.py)
                for qkey, (dt, dp) in {'standalone_fine': (0.01, 1.0), 'standalone_coarse': (0.1, 5.0)}.items():
                    dq = df.copy()
                    dq['temperature_C'] = np.round(dq['temperature_C'] / dt) * dt
                    dq['pressure_Pa'] = np.round(dq['pressure_Pa'] / dp) * dp
                    sq = M28.split_by_sensor_and_chunk(dq)
                    s1[qkey].extend(windows_from_df(sq[1])); s2[qkey].extend(windows_from_df(sq[2]))
    data = {}
    for k in s1:
        X = np.concatenate([np.array(s1[k]), np.array(s2[k])], axis=0).astype(np.float32)
        y = np.concatenate([np.zeros(len(s1[k])), np.ones(len(s2[k]))]).astype(np.float32)
        data[k] = (X, y)
        print(f"  {k}: {X.shape}", flush=True)
    return data


def evaluate(model, loader):
    model.eval(); correct = total = 0
    with torch.no_grad():
        for bx, by in loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            preds = (torch.sigmoid(model(bx)) > 0.5).float()
            correct += (preds == by).sum().item(); total += by.size(0)
    return correct / total


def train_one(model_class, X_tr, y_tr, X_va, y_va, X_te, y_te, epochs, seed, batch_size=64):
    torch.manual_seed(seed); np.random.seed(seed)
    mk = lambda X, y, sh: DataLoader(TensorDataset(torch.tensor(X), torch.tensor(y).unsqueeze(1)),
                                     batch_size=batch_size, shuffle=sh)
    tr_dl, va_dl, te_dl = mk(X_tr, y_tr, True), mk(X_va, y_va, False), mk(X_te, y_te, False)
    model = model_class().to(DEVICE)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    best_loss, no_improve, patience = float('inf'), 0, 8          # early stopping rule of the six-config scripts
    hist = []
    for ep in range(epochs):
        model.train(); tot = 0.0
        for bx, by in tr_dl:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            optimizer.zero_grad(); loss = criterion(model(bx), by); loss.backward(); optimizer.step()
            tot += loss.item() * bx.size(0)
        avg = tot / len(X_tr); scheduler.step()
        hist.append(dict(epoch=ep + 1, loss=avg, val=evaluate(model, va_dl), test=evaluate(model, te_dl)))
        if avg < best_loss - 1e-4: best_loss, no_improve = avg, 0
        else: no_improve += 1
        if no_improve >= patience: break
    h = pd.DataFrame(hist)
    best_val_ep = int(h.val.idxmax())
    return dict(acc_test_at_best_val=float(h.test.iloc[best_val_ep]), best_val_epoch=int(h.epoch.iloc[best_val_ep]),
                acc_val_best=float(h.val.max()), acc_test_last=float(h.test.iloc[-1]),
                acc_test_max=float(h.test.max()), epochs_run=int(len(h)), curve=h.to_dict('records'))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--protocol', choices=['val', 'published'], default='val',
                    help="val: 64/16/20 train/val/test, epoch chosen on val. "
                         "published: train on the full 80 %% with no validation split (exactly the published "
                         "protocol), report max-over-epochs-on-test and last epoch. Running both isolates "
                         "selection bias from the smaller training set.")
    a = ap.parse_args()
    print(f"device: {DEVICE}  protocol: {a.protocol}", flush=True)
    t0 = time.time()
    data = build_config_windows()
    rows, curves = [], {}
    for cfg in ['raw', 'filt', 'standalone_fine', 'hyb_fine', 'standalone_coarse', 'hyb_coarse']:
        X, y = data[cfg]
        # six-config split (test 20 %), then validation carved from the training 80 %
        X_tr80, X_te, y_tr80, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=M28.SEED)
        if a.protocol == 'val':
            X_tr, X_va, y_tr, y_va = train_test_split(X_tr80, y_tr80, test_size=0.2, stratify=y_tr80, random_state=M28.SEED)
        else:
            X_tr, y_tr, X_va, y_va = X_tr80, y_tr80, X_te, y_te     # "validation" = test, as in the six-config scripts
        for mname, mclass, epochs in [('cnn', M28.SensorCNN, 30), ('resnet', M28.ResNet1D, 25)]:
            for seed in SEEDS:
                r = train_one(mclass, X_tr, y_tr, X_va, y_va, X_te, y_te, epochs, seed)
                curves[f'{cfg}/{mname}/{seed}'] = r.pop('curve')
                rows.append(dict(config=cfg, model=mname, seed=seed, protocol=a.protocol, **r))
                print(f"  {cfg:17s} {mname:6s} seed={seed}  best-val-ep test={r['acc_test_at_best_val']:.4f} "
                      f"(ep {r['best_val_epoch']:2d})  last={r['acc_test_last']:.4f}  max-on-test={r['acc_test_max']:.4f}  "
                      f"[{time.time() - t0:.0f}s]", flush=True)
    df = pd.DataFrame(rows)
    suffix = '' if a.protocol == 'val' else '_published_protocol'
    df.to_csv(os.path.join(OUT_DIR, f'six_config_nn_revalidation{suffix}.csv'), index=False)
    with open(os.path.join(OUT_DIR, f'six_config_nn_curves{suffix}.json'), 'w') as f:
        json.dump(curves, f)

    pd.set_option('display.width', 220)
    g = df.groupby(['config', 'model']).agg(best_val_mean=('acc_test_at_best_val', 'mean'),
                                            best_val_std=('acc_test_at_best_val', 'std'),
                                            last_mean=('acc_test_last', 'mean'),
                                            max_on_test_mean=('acc_test_max', 'mean')).reset_index()
    g['published'] = [PUBLISHED[c][1 if m == 'cnn' else 2] / 100 for c, m in zip(g.config, g.model)]
    g['inflation_pp'] = (g.max_on_test_mean - g.best_val_mean) * 100
    order = ['raw', 'filt', 'standalone_fine', 'hyb_fine', 'standalone_coarse', 'hyb_coarse']
    g['config'] = pd.Categorical(g.config, order); g = g.sort_values(['model', 'config'])
    print("\n" + "=" * 120)
    print("SIX-CONFIG CNN / ResNet: published max-on-test vs honest best-validation-epoch test accuracy (3 seeds)")
    print("=" * 120)
    print(g.round(4).to_string(index=False))
    print(f"\nTotal {time.time() - t0:.0f}s")


if __name__ == '__main__':
    main()
