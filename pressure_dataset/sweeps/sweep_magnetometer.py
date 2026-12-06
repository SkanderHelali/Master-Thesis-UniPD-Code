#!/usr/bin/env python3
import os
import sys
import time
import warnings
warnings.filterwarnings('ignore')

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import pywt
from scipy.stats import kurtosis, skew, iqr, entropy
from scipy.signal import welch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from concurrent.futures import ProcessPoolExecutor

# Parameters
SEED = 2107491
WS = 128
SS = 64
DETREND_WIN = 50
FS = 30.5  # Estimated Fs from the dataset

REPO_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
DATA_ROOT = os.environ.get('THESIS_DATA_ROOT', os.path.join(REPO_DIR, 'data'))
CLEANED_DIR = os.path.join(DATA_ROOT, '11. Apr', '30Apr', 'external_data', 'cleaned_data')
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# Helper functions
def detrend_signal(signal, window_size=50):
    s = pd.Series(signal).astype(float)
    trend = s.rolling(window=int(window_size), center=True).mean().bfill().ffill()
    return (s - trend).values

def spectral_entropy_fn(signal, fs=1.0):
    f, Pxx = welch(signal, fs=fs, nperseg=min(len(signal), 256))
    s = np.sum(Pxx)
    if s == 0: return 0
    return entropy(Pxx / s)

def hjorth_params(signal):
    if len(signal) < 3: return 0, 0, 0
    d1, d2 = np.diff(signal), np.diff(signal, n=2)
    v0, v1, v2 = np.var(signal), np.var(d1), np.var(d2)
    activity = v0
    mobility = np.sqrt(v1 / v0) if v0 > 0 else 0
    complexity = (np.sqrt(v2 / v1) / mobility) if (v1 > 0 and mobility > 0) else 0
    return activity, mobility, complexity

def extract_axis_features(win, axis_name, fs):
    feats = {}
    feats[f'{axis_name}_std'] = np.std(win)
    feats[f'{axis_name}_var'] = np.var(win)
    feats[f'{axis_name}_skew'] = skew(win)
    feats[f'{axis_name}_kurtosis'] = kurtosis(win)
    feats[f'{axis_name}_iqr'] = iqr(win)
    if len(win) > 2:
        feats[f'{axis_name}_autocorr_1'] = np.corrcoef(win[:-1], win[1:])[0, 1]
    else:
        feats[f'{axis_name}_autocorr_1'] = 0
    a, m, c = hjorth_params(win)
    feats[f'{axis_name}_hjorth_activity'] = a
    feats[f'{axis_name}_hjorth_mobility'] = m
    feats[f'{axis_name}_hjorth_complexity'] = c
    feats[f'{axis_name}_spectral_entropy'] = spectral_entropy_fn(win, fs)
    try:
        coeffs = pywt.wavedec(win, 'db4', level=min(4, pywt.dwt_max_level(len(win), 'db4')))
        for i, c_arr in enumerate(coeffs):
            feats[f'{axis_name}_wavelet_energy_{i}'] = np.sum(c_arr ** 2)
    except:
        pass
    return feats

def wavelet_notch_naive(signal, wavelet='db4', level=4):
    orig_len = len(signal)
    max_level = pywt.dwt_max_level(orig_len, wavelet)
    actual_level = min(level, max_level)
    if actual_level == 0:
        return signal.copy()
    
    coeffs = pywt.wavedec(signal, wavelet, level=actual_level)
    new_coeffs = [coeffs[0]]
    for i in range(1, len(coeffs)):
        new_coeffs.append(np.zeros_like(coeffs[i]))
    
    filtered = pywt.waverec(new_coeffs, wavelet)
    return filtered[:orig_len]

# Data caching
def load_all_chunks():
    print("Loading magnetometer chunks from cleaned CSVs...", flush=True)
    files = ['new_6o1_1_cleaned.csv', 'new_6o1_2_cleaned.csv', 'new_6o1_3_cleaned.csv']
    chunks = []
    
    for fn in files:
        path = os.path.join(CLEANED_DIR, fn)
        if not os.path.exists(path):
            print(f"  Warning: {path} not found!")
            continue
        print(f"  Reading {fn}...", flush=True)
        # only the required columns
        df = pd.read_csv(path, usecols=['timestamp_us', 'mag1_x', 'mag1_y', 'mag1_z', 'mag2_x', 'mag2_y', 'mag2_z'])
        
        tdiff = df['timestamp_us'].diff().fillna(0)
        # Wrap is diff < -2e9, Gap is diff > 1e6 (1s)
        chunk_mask = (tdiff < -2e9) | (tdiff > 1_000_000)
        df['chunk_id'] = chunk_mask.cumsum()
        
        for cid, chunk_df in df.groupby('chunk_id'):
            if len(chunk_df) < WS: continue
            chunks.append({
                'mag1_x': chunk_df['mag1_x'].values,
                'mag1_y': chunk_df['mag1_y'].values,
                'mag1_z': chunk_df['mag1_z'].values,
                'mag2_x': chunk_df['mag2_x'].values,
                'mag2_y': chunk_df['mag2_y'].values,
                'mag2_z': chunk_df['mag2_z'].values,
            })
    print(f"Loaded {len(chunks)} chunks in total.", flush=True)
    return chunks

# Chunks are loaded at import time so workers inherit them
RAW_CHUNKS = load_all_chunks()

# Chronological split of the chunks
def split_train_test_chunks(chunks, test_hours=15.0):
    test_sec = test_hours * 3600.0
    accum_sec = 0.0
    test_idx = len(chunks)
    for idx in range(len(chunks) - 1, -1, -1):
        ch_len_sec = len(chunks[idx]['mag1_x']) / FS
        accum_sec += ch_len_sec
        test_idx = idx
        if accum_sec >= test_sec:
            break
    return chunks[:test_idx], chunks[test_idx:]

def slice_training_chunks(train_pool, target_hours):
    target_sec = target_hours * 3600.0
    sliced = []
    accum_sec = 0.0
    for ch in train_pool:
        ch_len_sec = len(ch['mag1_x']) / FS
        if accum_sec + ch_len_sec >= target_sec:
            needed_sec = target_sec - accum_sec
            needed_samples = int(needed_sec * FS)
            if needed_samples >= WS:
                sliced.append({
                    'mag1_x': ch['mag1_x'][:needed_samples],
                    'mag1_y': ch['mag1_y'][:needed_samples],
                    'mag1_z': ch['mag1_z'][:needed_samples],
                    'mag2_x': ch['mag2_x'][:needed_samples],
                    'mag2_y': ch['mag2_y'][:needed_samples],
                    'mag2_z': ch['mag2_z'][:needed_samples],
                })
            break
        else:
            sliced.append(ch)
            accum_sec += ch_len_sec
    return sliced

# Chunk features
def extract_features_for_chunks(chunks, step, defense):
    feats = []
    labels = []
    
    for ch in chunks:
        # both sensors (class 0 = mag1, class 1 = mag2)
        for label, sensor_prefix in [(0, 'mag1'), (1, 'mag2')]:
            x_raw = ch[f'{sensor_prefix}_x']
            y_raw = ch[f'{sensor_prefix}_y']
            z_raw = ch[f'{sensor_prefix}_z']
            
            # defence
            if defense == 'raw':
                x_proc = x_raw.copy()
                y_proc = y_raw.copy()
                z_proc = z_raw.copy()
            elif defense == 'standalone':
                x_proc = np.round(x_raw / step) * step
                y_proc = np.round(y_raw / step) * step
                z_proc = np.round(z_raw / step) * step
            elif defense == 'hybrid':
                mu_x = np.mean(x_raw)
                x_filt = wavelet_notch_naive(x_raw - mu_x, 'db4', 4) + mu_x
                x_proc = np.round(x_filt / step) * step
                mu_y = np.mean(y_raw)
                y_filt = wavelet_notch_naive(y_raw - mu_y, 'db4', 4) + mu_y
                y_proc = np.round(y_filt / step) * step
                mu_z = np.mean(z_raw)
                z_filt = wavelet_notch_naive(z_raw - mu_z, 'db4', 4) + mu_z
                z_proc = np.round(z_filt / step) * step
                
            # detrend the processed signal
            x_n = detrend_signal(x_proc, DETREND_WIN)
            y_n = detrend_signal(y_proc, DETREND_WIN)
            z_n = detrend_signal(z_proc, DETREND_WIN)
            
            for i in range(0, len(x_raw) - WS, SS):
                combined = {}
                combined.update(extract_axis_features(x_n[i:i+WS], 'x', FS))
                combined.update(extract_axis_features(y_n[i:i+WS], 'y', FS))
                combined.update(extract_axis_features(z_n[i:i+WS], 'z', FS))
                feats.append(combined)
                labels.append(label)
                
    if len(feats) == 0:
        return pd.DataFrame(), np.array([])
    return pd.DataFrame(feats).fillna(0), np.array(labels)

# Task worker for the sweep map
def evaluate_sweep_step(step, defense, train_chunks, test_chunks):
    X_train, y_train = extract_features_for_chunks(train_chunks, step, defense)
    X_test, y_test = extract_features_for_chunks(test_chunks, step, defense)
    
    if len(y_train) < 10 or len(y_test) < 10:
        return {
            'step': step, 'defense': defense, 'accuracy': np.nan, 'mae': np.nan, 'mse': np.nan
        }
        
    # MAE and MSE of the raw chunks against the processed chunks, over the 3 axes of both sensors
    total_samples = 0
    sum_abs = 0.0
    sum_sq = 0.0
    
    for ch in train_chunks + test_chunks:
        for sensor_prefix in ['mag1', 'mag2']:
            for axis in ['x', 'y', 'z']:
                raw = ch[f'{sensor_prefix}_{axis}']
                if defense == 'raw':
                    proc = raw
                elif defense == 'standalone':
                    proc = np.round(raw / step) * step
                elif defense == 'hybrid':
                    mu = np.mean(raw)
                    filt = wavelet_notch_naive(raw - mu, 'db4', 4) + mu
                    proc = np.round(filt / step) * step
                
                diff = proc - raw
                sum_abs += np.sum(np.abs(diff))
                sum_sq += np.sum(diff ** 2)
                total_samples += len(raw)
                
    mae = sum_abs / total_samples
    mse = sum_sq / total_samples
    
    clf = RandomForestClassifier(n_estimators=100, min_samples_leaf=2, random_state=SEED, n_jobs=-1)
    clf.fit(X_train, y_train)
    acc = accuracy_score(y_test, clf.predict(X_test))
    
    return {
        'step': step,
        'defense': defense,
        'accuracy': acc,
        'mae': mae,
        'mse': mse
    }

def pool_worker_unpack(args):
    return evaluate_sweep_step(*args)

def main():
    print("==========================================================")
    print("Starting Magnetometer Anti-Profiling Analysis")
    print("==========================================================")
    
    # Chronological split: the total is ~130 hours; the last 15 hours are the holdout test set
    # and the first 115 hours form the training pool.
    train_pool, test_chunks = split_train_test_chunks(RAW_CHUNKS, test_hours=15.0)
    
    pool_dur = sum(len(c['mag1_x']) for c in train_pool) / (FS * 3600.0)
    test_dur = sum(len(c['mag1_x']) for c in test_chunks) / (FS * 3600.0)
    print(f"Training Pool: {pool_dur:.2f} hours")
    print(f"Holdout Test Set: {test_dur:.2f} hours")
    
    # The sweep uses a 5.0-hour training slice from the pool
    sweep_train_chunks = slice_training_chunks(train_pool, 5.0)
    # and a 5.0-hour subset of the test chunks
    sweep_test_chunks = slice_training_chunks(test_chunks, 5.0)
    
    # step sizes
    steps = [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0]
    
    tasks = []
    for s in steps:
        tasks.append((s, 'standalone', sweep_train_chunks, sweep_test_chunks))
    for s in steps:
        tasks.append((s, 'hybrid', sweep_train_chunks, sweep_test_chunks))
        
    print(f"Running sweep on {len(tasks)} tasks (14 steps x 2 defenses)...", flush=True)
    
    t0 = time.time()
    n_cpus = os.cpu_count() or 4
    max_workers = max(1, n_cpus - 2)
    
    sweep_results = []
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = executor.map(pool_worker_unpack, tasks)
        for i, res in enumerate(futures):
            sweep_results.append(res)
            print(f"  Processed {i+1}/{len(tasks)} evaluations in {time.time() - t0:.1f}s (Step: {res['step']}, Def: {res['defense']}, Acc: {res['accuracy']:.4f})", flush=True)
            
    df_sweep = pd.DataFrame(sweep_results)
    sweep_csv = os.path.join(OUT_DIR, 'magnetometer_sweep_results.csv')
    df_sweep.to_csv(sweep_csv, index=False)
    print(f"\nSaved sweep results to: {sweep_csv}")
    
    # Sweet spot for the WNN+QT hybrid: accuracy closest to 50% (chance) with minimum MAE
    hybrid_df = df_sweep[df_sweep['defense'] == 'hybrid'].copy()
    # step that achieves < 60% accuracy (or the lowest accuracy if none does)
    below_60 = hybrid_df[hybrid_df['accuracy'] < 0.60]
    if not below_60.empty:
        # the smallest such step preserves utility
        sweet_spot_res = below_60.sort_values('step').iloc[0]
    else:
        sweet_spot_res = hybrid_df.sort_values('accuracy').iloc[0]
        
    sweet_spot_step = sweet_spot_res['step']
    print(f"\nIdentified Magnetometer Sweet Spot: {sweet_spot_step} uT")
    print(f"  Accuracy: {sweet_spot_res['accuracy']*100:.2f}% (MAE: {sweet_spot_res['mae']:.4f} uT)")
    
    # Data requirements experiment at the sweet spot
    print("\n==========================================================")
    print(f"Running Data Requirements Experiment (Sweet Spot = {sweet_spot_step} uT)")
    print("==========================================================")
    
    # training hours to evaluate
    hours_list = [0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0]
    req_results = []
    
    # holdout test features at the sweet spot
    print("Extracting Holdout Test Set features...", flush=True)
    X_test_raw, y_test_raw = extract_features_for_chunks(test_chunks, sweet_spot_step, 'raw')
    X_test_hyb, y_test_hyb = extract_features_for_chunks(test_chunks, sweet_spot_step, 'hybrid')
    print(f"  Holdout Test Set has {len(y_test_raw)} windows.", flush=True)
    
    for h in hours_list:
        if h > pool_dur:
            h = pool_dur
            
        print(f"Evaluating H = {h:.1f} hours of training data...", flush=True)
        sliced_train_chunks = slice_training_chunks(train_pool, h)
        
        X_train_raw, y_train_raw = extract_features_for_chunks(sliced_train_chunks, sweet_spot_step, 'raw')
        X_train_hyb, y_train_hyb = extract_features_for_chunks(sliced_train_chunks, sweet_spot_step, 'hybrid')
        
        if len(y_train_raw) < 10:
            print(f"  Skipping H = {h:.1f} (too few samples)")
            continue
            
        # Raw accuracy; internal = random 80/20 split on the training data
        indices = np.arange(len(y_train_raw))
        np.random.seed(SEED)
        np.random.shuffle(indices)
        split_idx = int(0.8 * len(indices))
        tr_idx, val_idx = indices[:split_idx], indices[split_idx:]
        
        clf = RandomForestClassifier(n_estimators=100, min_samples_leaf=2, random_state=SEED, n_jobs=-1)
        clf.fit(X_train_raw.iloc[tr_idx], y_train_raw[tr_idx])
        internal_acc_raw = accuracy_score(y_train_raw[val_idx], clf.predict(X_train_raw.iloc[val_idx]))
        
        clf = RandomForestClassifier(n_estimators=100, min_samples_leaf=2, random_state=SEED, n_jobs=-1)
        clf.fit(X_train_raw, y_train_raw)
        external_acc_raw = accuracy_score(y_test_raw, clf.predict(X_test_raw))
        
        # Hybrid sweet spot accuracy (internal split)
        clf = RandomForestClassifier(n_estimators=100, min_samples_leaf=2, random_state=SEED, n_jobs=-1)
        clf.fit(X_train_hyb.iloc[tr_idx], y_train_hyb[tr_idx])
        internal_acc_hyb = accuracy_score(y_train_hyb[val_idx], clf.predict(X_train_hyb.iloc[val_idx]))
        
        clf = RandomForestClassifier(n_estimators=100, min_samples_leaf=2, random_state=SEED, n_jobs=-1)
        clf.fit(X_train_hyb, y_train_hyb)
        external_acc_hyb = accuracy_score(y_test_hyb, clf.predict(X_test_hyb))
        
        print(f"  Raw:    Internal = {internal_acc_raw*100:.2f}%, External = {external_acc_raw*100:.2f}%")
        print(f"  Hybrid: Internal = {internal_acc_hyb*100:.2f}%, External = {external_acc_hyb*100:.2f}%")
        
        req_results.append({
            'hours': h,
            'train_windows': len(y_train_raw),
            'raw_internal_acc': internal_acc_raw,
            'raw_external_acc': external_acc_raw,
            'hybrid_internal_acc': internal_acc_hyb,
            'hybrid_external_acc': external_acc_hyb
        })
        
        if h == pool_dur:
            break
            
    df_req = pd.DataFrame(req_results)
    req_csv = os.path.join(OUT_DIR, 'magnetometer_required_data_analysis.csv')
    df_req.to_csv(req_csv, index=False)
    print(f"\nSaved required data results to: {req_csv}")
    print("\nRequired Data Summary Table:")
    print(df_req)
    
if __name__ == '__main__':
    main()
