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
from scipy.signal import get_window
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Constants
SEED = 2107491
CHUNK_GAP_MS = 30000
WS = 256
SS = 128
FS = 5.0  # 5 Hz sampling rate

REPO_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
DATA_ROOT = os.environ.get('THESIS_DATA_ROOT', os.path.join(REPO_DIR, 'data'))

# Precompute Hann window and RFFT frequencies globally
HANN_WINDOW = get_window('hann', WS)
PEAK_FREQ_LOOKUP = np.fft.rfftfreq(WS, d=1/FS)

# Math and feature helpers
def fast_psd(w):
    xw = w * HANN_WINDOW
    return np.abs(np.fft.rfft(xw))**2

def fast_entropy_opt(probs):
    s = np.sum(probs)
    if s <= 0: return 0
    p = probs / s
    p = p[p > 0]
    return -np.sum(p * np.log(p))

def hjorth_opt(sig, v0):
    if len(sig) < 3: return 0, 0, 0
    v1 = np.var(np.diff(sig))
    v2 = np.var(np.diff(sig, n=2))
    a = v0
    m = np.sqrt(v1/v0) if v0 > 0 else 0
    c = (np.sqrt(v2/v1)/m) if v1 > 0 and m > 0 else 0
    return a, m, c

def fast_corr_1_opt(w):
    if len(w) < 2: return 0
    x = w[:-1]
    y = w[1:]
    mx = np.mean(x)
    my = np.mean(y)
    x_dem = x - mx
    y_dem = y - my
    cov = np.mean(x_dem * y_dem)
    sx = np.sqrt(np.mean(x_dem**2))
    sy = np.sqrt(np.mean(y_dem**2))
    if sx < 1e-6 or sy < 1e-6: return 0
    return cov / (sx * sy)

def fast_corr_2_opt(w):
    if len(w) < 3: return 0
    x = w[:-2]
    y = w[2:]
    mx = np.mean(x)
    my = np.mean(y)
    x_dem = x - mx
    y_dem = y - my
    cov = np.mean(x_dem * y_dem)
    sx = np.sqrt(np.mean(x_dem**2))
    sy = np.sqrt(np.mean(y_dem**2))
    if sx < 1e-6 or sy < 1e-6: return 0
    return cov / (sx * sy)

def win_feats_opt(w):
    f = {}
    v = np.mean(w**2)
    s = np.sqrt(v)
    f['std'] = s
    f['var'] = v
    f['skew'] = np.mean(w**3) / (s**3) if s > 1e-9 else 0
    f['kurtosis'] = np.mean(w**4) / (v**2) - 3 if v > 1e-9 else -3
    
    q75, q25 = np.percentile(w, [75, 25])
    f['iqr'] = q75 - q25
    
    f['autocorr_1'] = fast_corr_1_opt(w)
    f['autocorr_2'] = fast_corr_2_opt(w)
    
    a, m, c = hjorth_opt(w, v)
    f['hjorth_activity'] = a
    f['hjorth_mobility'] = m
    f['hjorth_complexity'] = c
    
    if len(w) >= 3:
        segs = np.lib.stride_tricks.sliding_window_view(w, 3)
        args = np.argsort(segs, axis=1)
        packed = args[:, 0] * 9 + args[:, 1] * 3 + args[:, 2]
        _, counts = np.unique(packed, return_counts=True)
        probs = counts / len(segs)
        f['perm_entropy'] = -np.sum(probs * np.log(probs))
    else:
        f['perm_entropy'] = 0
        
    P = fast_psd(w)
    f['spectral_entropy'] = fast_entropy_opt(P)
    f['peak_freq'] = PEAK_FREQ_LOOKUP[np.argmax(P)] if len(P) > 0 else 0
    
    try:
        cs = pywt.wavedec(w, 'db4', level=min(4, pywt.dwt_max_level(len(w), 'db4')))
        for i, cv in enumerate(cs):
            f[f'wavelet_energy_{i}'] = np.sum(cv**2)
            cv_abs = np.abs(cv)
            s_abs = np.sum(cv_abs)
            if s_abs > 0:
                cn = cv_abs / s_abs
                cn = cn[cn > 0]
                f[f'wavelet_entropy_{i}'] = -np.sum(cn * np.log(cn))
            else:
                f[f'wavelet_entropy_{i}'] = 0
    except:
        pass
    return f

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

# Data loading
def load_bmp280():
    print("Loading BMP280 dataset chronologically...", flush=True)
    data_dir_old = os.path.join(DATA_ROOT, '11. Apr', '16-23April', 'data')
    data_dir_new = os.path.join(DATA_ROOT, '12. May', '21May', 'data')
    data_dir_var1 = os.path.join(data_dir_new, 'variable_temp')
    data_dir_var2 = os.path.join(data_dir_var1, 'newer')
    
    datasets = [
        (data_dir_old, 'PT_sensor_data_20260420_161431.csv'),
        (data_dir_old, 'PT2_sensor_data_20260422_013337.csv'),
        (data_dir_new, 'PT_sensor_data_20260517_115847.csv'),
        (data_dir_new, 'PT_sensor_data_20260518_110101.csv'),
        (data_dir_new, 'PT_sensor_data_20260519_133101.csv'),
        (data_dir_var1, 'PT_sensor_data_20260520_115843.csv'),
        (data_dir_var2, 'PT_sensor_data_20260520_173022.csv'),
    ]
    
    chunks = []
    for d, fn in datasets:
        path = os.path.join(d, fn)
        if not os.path.exists(path): continue
        df = pd.read_csv(path, low_memory=False)
        for c in ['timestamp_ms', 'temperature_C', 'pressure_Pa', 'arduino_millis']:
            if c in df.columns: df[c] = pd.to_numeric(df[c], errors='coerce')
        df = df.dropna(subset=['temperature_C', 'pressure_Pa']).sort_values('timestamp_ms').reset_index(drop=True)
        
        for sid in [1, 2]:
            sdf = df[df['sensor_id'] == sid].sort_values('arduino_millis').copy().reset_index(drop=True)
            if len(sdf) == 0: continue
            sdf['chunk_id'] = (sdf['arduino_millis'].diff().fillna(0) > CHUNK_GAP_MS).cumsum()
            for cid, chunk in sdf.groupby('chunk_id'):
                if len(chunk) < WS: continue
                chunks.append({
                    'sensor_id': sid,
                    'temperature_C': chunk['temperature_C'].values,
                    'pressure_Pa': chunk['pressure_Pa'].values
                })
    return chunks

def load_ms5607():
    print("Loading MS5607 dataset chronologically...", flush=True)
    ms_dir = os.path.join(DATA_ROOT, '9. Feb', '19Feb', 'ms5607')
    datasets = ['output.csv', 'output2.csv', 'output3.csv', 'output4.csv']
    chunks = []
    for fn in datasets:
        path = os.path.join(ms_dir, fn)
        if not os.path.exists(path): continue
        df = pd.read_csv(path, low_memory=False)
        df = df[df['event'] == 'sample'].copy()
        df['measurement'] = pd.to_numeric(df['measurement'], errors='coerce')
        df['ts'] = pd.to_numeric(df['ts'], errors='coerce')
        df['label'] = pd.to_numeric(df['label'], errors='coerce')
        df = df.dropna(subset=['measurement', 'ts', 'label'])
        
        temp_df = df[df['rail'] == 'temperature_C'][['ts', 'label', 'measurement']].copy().rename(columns={'measurement': 'temperature_C'})
        press_df = df[df['rail'] == 'pressure_Pa'][['ts', 'label', 'measurement']].copy().rename(columns={'measurement': 'pressure_Pa'})
        temp_df['_idx'] = temp_df.groupby(['ts', 'label']).cumcount()
        press_df['_idx'] = press_df.groupby(['ts', 'label']).cumcount()
        
        merged = pd.merge(temp_df, press_df, on=['ts', 'label', '_idx'], how='inner').drop(columns=['_idx'])
        merged = merged.rename(columns={'label': 'sensor_id'})
        merged['sensor_id'] = merged['sensor_id'].astype(int)
        
        for sid in [1, 2]:
            sdf = merged[merged['sensor_id'] == sid].sort_values('ts').copy().reset_index(drop=True)
            if len(sdf) == 0: continue
            sdf['chunk_id'] = (sdf['ts'].diff().fillna(0) > CHUNK_GAP_MS).cumsum()
            for cid, chunk in sdf.groupby('chunk_id'):
                if len(chunk) < WS: continue
                chunks.append({
                    'sensor_id': sid,
                    'temperature_C': chunk['temperature_C'].values,
                    'pressure_Pa': chunk['pressure_Pa'].values
                })
    return chunks

def load_lps22hb():
    print("Loading LPS22HB dataset chronologically...", flush=True)
    lps_dir = os.path.join(DATA_ROOT, '9. Feb', '19Feb', 'lps22hb')
    datasets = ['output.csv', 'output2.csv']
    chunks = []
    for fn in datasets:
        path = os.path.join(lps_dir, fn)
        if not os.path.exists(path): continue
        df = pd.read_csv(path, low_memory=False)
        df = df[df['event'] == 'sample'].copy()
        df['measurement'] = pd.to_numeric(df['measurement'], errors='coerce')
        df['ts'] = pd.to_numeric(df['ts'], errors='coerce')
        df['label'] = pd.to_numeric(df['label'], errors='coerce')
        df = df.dropna(subset=['measurement', 'ts', 'label'])
        
        temp_df = df[df['rail'] == 'temperature_C'][['ts', 'label', 'measurement']].copy().rename(columns={'measurement': 'temperature_C'})
        press_df = df[df['rail'] == 'pressure_Pa'][['ts', 'label', 'measurement']].copy().rename(columns={'measurement': 'pressure_Pa'})
        temp_df['_idx'] = temp_df.groupby(['ts', 'label']).cumcount()
        press_df['_idx'] = press_df.groupby(['ts', 'label']).cumcount()
        
        merged = pd.merge(temp_df, press_df, on=['ts', 'label', '_idx'], how='inner').drop(columns=['_idx'])
        merged = merged.rename(columns={'label': 'sensor_id'})
        merged['sensor_id'] = merged['sensor_id'].astype(int)
        
        for sid in [1, 2]:
            sdf = merged[merged['sensor_id'] == sid].sort_values('ts').copy().reset_index(drop=True)
            if len(sdf) == 0: continue
            sdf['chunk_id'] = (sdf['ts'].diff().fillna(0) > CHUNK_GAP_MS).cumsum()
            for cid, chunk in sdf.groupby('chunk_id'):
                if len(chunk) < WS: continue
                chunks.append({
                    'sensor_id': sid,
                    'temperature_C': chunk['temperature_C'].values,
                    'pressure_Pa': chunk['pressure_Pa'].values
                })
    return chunks

# Split chronological chunks into a training pool and a fixed test set
def split_train_test_chunks(chunks, test_hours=15.0):
    s1_chunks = [c for c in chunks if c['sensor_id'] == 1]
    s2_chunks = [c for c in chunks if c['sensor_id'] == 2]
    
    # Reserve the LAST test_hours of data for each sensor as test chunks
    test_sec = test_hours * 3600.0
    
    def extract_end_chunks(s_chunks):
        accum_sec = 0.0
        test_idx = len(s_chunks)
        for idx in range(len(s_chunks) - 1, -1, -1):
            ch_len_sec = len(s_chunks[idx]['temperature_C']) / FS
            accum_sec += ch_len_sec
            test_idx = idx
            if accum_sec >= test_sec:
                break
        return s_chunks[:test_idx], s_chunks[test_idx:]
    
    s1_train, s1_test = extract_end_chunks(s1_chunks)
    s2_train, s2_test = extract_end_chunks(s2_chunks)
    
    train_pool = s1_train + s2_train
    test_chunks = s1_test + s2_test
    
    return train_pool, test_chunks

# Slice training chunks to a target number of hours
def slice_training_chunks(train_pool, target_hours):
    # chronological training chunks covering target_hours per sensor
    s1_train = [c for c in train_pool if c['sensor_id'] == 1]
    s2_train = [c for c in train_pool if c['sensor_id'] == 2]
    
    target_sec = target_hours * 3600.0
    
    def slice_sensor(s_chunks):
        sliced = []
        accum_sec = 0.0
        for ch in s_chunks:
            ch_len_sec = len(ch['temperature_C']) / FS
            if accum_sec + ch_len_sec >= target_sec:
                # slice the last chunk partially to hit the duration
                needed_sec = target_sec - accum_sec
                needed_samples = int(needed_sec * FS)
                if needed_samples >= WS:
                    sliced.append({
                        'sensor_id': ch['sensor_id'],
                        'temperature_C': ch['temperature_C'][:needed_samples],
                        'pressure_Pa': ch['pressure_Pa'][:needed_samples]
                    })
                break
            else:
                sliced.append(ch)
                accum_sec += ch_len_sec
        return sliced
        
    return slice_sensor(s1_train) + slice_sensor(s2_train)

# Feature extraction for a slice and configuration
def extract_features_for_chunks(chunks, t_step, p_step, defense):
    feats = []
    labels = []
    
    for ch in chunks:
        t_raw = ch['temperature_C']
        p_raw = ch['pressure_Pa']
        
        if defense == 'raw':
            t_proc = t_raw.copy()
            p_proc = p_raw.copy()
        elif defense == 'hybrid':
            # wavelet filter, then quantization
            mu_t = np.mean(t_raw)
            t_filt = wavelet_notch_naive(t_raw - mu_t, 'db4', 4) + mu_t
            t_proc = np.round(t_filt / t_step) * t_step
            
            mu_p = np.mean(p_raw)
            p_filt = wavelet_notch_naive(p_raw - mu_p, 'db4', 4) + mu_p
            p_proc = np.round(p_filt / p_step) * p_step
            
        for i in range(0, len(t_raw) - WS, SS):
            wp = p_proc[i:i+WS] - np.mean(p_proc[i:i+WS])
            wt = t_proc[i:i+WS] - np.mean(t_proc[i:i+WS])
            
            fp = win_feats_opt(wp)
            ft = win_feats_opt(wt)
            
            combined = {}
            for k, v in fp.items(): combined[f'p_{k}'] = v
            for k, v in ft.items(): combined[f't_{k}'] = v
            
            feats.append(combined)
            labels.append(ch['sensor_id'] - 1)
            
    if len(feats) == 0:
        return pd.DataFrame(), np.array([])
    return pd.DataFrame(feats).fillna(0), np.array(labels)

# Experiment loop for one sensor
def run_sensor_experiment(sensor_name, chunks, t_step, p_step, target_hours_list):
    print(f"\n=== Running Data Requirements Experiment for {sensor_name} ===")
    
    train_pool, test_chunks = split_train_test_chunks(chunks, test_hours=15.0)
    
    # duration of pool and test chunks
    pool_dur = sum(len(c['temperature_C']) for c in train_pool) / (2.0 * FS * 3600.0)
    test_dur = sum(len(c['temperature_C']) for c in test_chunks) / (2.0 * FS * 3600.0)
    print(f"  Training Pool: {pool_dur:.2f} hours per sensor")
    print(f"  Holdout Test Set: {test_dur:.2f} hours per sensor")
    
    # features of the fixed test set, extracted once
    print("  Extracting Holdout Test Set features...", flush=True)
    X_test_raw, y_test_raw = extract_features_for_chunks(test_chunks, t_step, p_step, 'raw')
    X_test_hyb, y_test_hyb = extract_features_for_chunks(test_chunks, t_step, p_step, 'hybrid')
    print(f"    Holdout Test Set has {len(y_test_raw)} windows.", flush=True)
    
    results = []
    
    for h in target_hours_list:
        if h > pool_dur:
            # the pool holds fewer hours: use all of it
            h = pool_dur
            
        print(f"  Evaluating H = {h:.1f} hours of training data...", flush=True)
        sliced_train_chunks = slice_training_chunks(train_pool, h)
        
        X_train_raw, y_train_raw = extract_features_for_chunks(sliced_train_chunks, t_step, p_step, 'raw')
        X_train_hyb, y_train_hyb = extract_features_for_chunks(sliced_train_chunks, t_step, p_step, 'hybrid')
        
        if len(y_train_raw) < 10:
            print(f"    Skipping H = {h:.1f} (too few samples: {len(y_train_raw)})")
            continue
            
        # Raw baseline
        # Internal CV accuracy (80/20 train/test split on training data)
        X_tr, X_val, y_tr, y_val = train_test_split(X_train_raw, y_train_raw, test_size=0.2, stratify=y_train_raw, random_state=SEED)
        clf = RandomForestClassifier(n_estimators=100, min_samples_leaf=2, random_state=SEED, n_jobs=-1)
        clf.fit(X_tr, y_tr)
        internal_acc_raw = accuracy_score(y_val, clf.predict(X_val))
        
        # Train on full training subset, test on fixed test set
        clf = RandomForestClassifier(n_estimators=100, min_samples_leaf=2, random_state=SEED, n_jobs=-1)
        clf.fit(X_train_raw, y_train_raw)
        external_acc_raw = accuracy_score(y_test_raw, clf.predict(X_test_raw))
        
        # Hybrid sweet spot
        # Internal CV accuracy
        X_tr_h, X_val_h, y_tr_h, y_val_h = train_test_split(X_train_hyb, y_train_hyb, test_size=0.2, stratify=y_train_hyb, random_state=SEED)
        clf = RandomForestClassifier(n_estimators=100, min_samples_leaf=2, random_state=SEED, n_jobs=-1)
        clf.fit(X_tr_h, y_tr_h)
        internal_acc_hyb = accuracy_score(y_val_h, clf.predict(X_val_h))
        
        # Train on full training subset, test on fixed test set
        clf = RandomForestClassifier(n_estimators=100, min_samples_leaf=2, random_state=SEED, n_jobs=-1)
        clf.fit(X_train_hyb, y_train_hyb)
        external_acc_hyb = accuracy_score(y_test_hyb, clf.predict(X_test_hyb))
        
        print(f"    Raw:    Internal = {internal_acc_raw*100:.2f}%, External = {external_acc_raw*100:.2f}%")
        print(f"    Hybrid: Internal = {internal_acc_hyb*100:.2f}%, External = {external_acc_hyb*100:.2f}%")
        
        results.append({
            'sensor': sensor_name,
            'hours': h,
            'train_windows': len(y_train_raw),
            'raw_internal_acc': internal_acc_raw,
            'raw_external_acc': external_acc_raw,
            'hybrid_internal_acc': internal_acc_hyb,
            'hybrid_external_acc': external_acc_hyb
        })
        
        if h == pool_dur:
            break
            
    return results

def main():
    print("==========================================================")
    # training hours to evaluate
    hours_list = [0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0]
    
    all_results = []
    
    # BMP280
    bmp_chunks = load_bmp280()
    bmp_res = run_sensor_experiment('BMP280', bmp_chunks, 0.25, 3.0, hours_list)
    all_results.extend(bmp_res)
    
    # MS5607
    ms_chunks = load_ms5607()
    ms_res = run_sensor_experiment('MS5607', ms_chunks, 0.25, 4.0, hours_list)
    all_results.extend(ms_res)
    
    # LPS22HB
    lps_chunks = load_lps22hb()
    lps_res = run_sensor_experiment('LPS22HB', lps_chunks, 0.25, 2.0, hours_list)
    all_results.extend(lps_res)
    
    df = pd.DataFrame(all_results)
    out_csv = os.path.join(REPO_DIR, 'pressure_dataset', 'sweeps', 'required_data_analysis.csv')
    df.to_csv(out_csv, index=False)
    print(f"\nSaved all results to: {out_csv}")
    
    print("\nSummary Table:")
    pd.set_option('display.max_rows', None)
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 1000)
    print(df)

if __name__ == "__main__":
    main()
