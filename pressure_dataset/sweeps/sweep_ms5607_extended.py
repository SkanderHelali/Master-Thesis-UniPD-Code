#!/usr/bin/env python3
"""
sweep_ms5607_extended.py: extended 2D quantization sweep for MS5607 sensor data

Same pipeline as the BMP280 extended sweep (sweep_quantization_extended.py), adapted
for the MS5607 long-format CSV data in 9. Feb/19Feb/ms5607/.

MS5607 CSV format (long/melted):
  ts,sensor,label,measurement,rail,val,event

Differences from BMP280:
  - No sensor_id column — uses 'label' (1 or 2)
  - No arduino_millis — uses 'ts' (epoch ms)
  - Temperature and pressure are separate rows (rail = temperature_C / pressure_Pa)
  - Non-sample rows (config, calibration, raw, trigger) must be filtered

Grid: ΔT up to 0.30°C, ΔP up to 15.0 Pa (same as BMP280 extended sweep)
Defenses: Standalone Quantization, WNN + Quantization Hybrid
Metrics: RF Accuracy, MAE, MSE for both temperature and pressure
"""
import os
import sys
import time
import warnings
warnings.filterwarnings('ignore')

# Thread limits for sub-libraries to prevent thrashing
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import pywt
from scipy.signal import get_window
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from concurrent.futures import ProcessPoolExecutor

# Parameters (same as the BMP280 sweep)
SEED = 2107491
CHUNK_GAP_MS = 30000
WS = 256
SS = 128

REPO_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
DATA_ROOT = os.environ.get('THESIS_DATA_ROOT', os.path.join(REPO_DIR, 'data'))
MS5607_DIR = os.path.join(DATA_ROOT, '9. Feb', '19Feb', 'ms5607')

DATASETS = [
    (MS5607_DIR, 'output.csv',  'Run1'),
    (MS5607_DIR, 'output2.csv', 'Run2'),
    (MS5607_DIR, 'output3.csv', 'Run3'),
    (MS5607_DIR, 'output4.csv', 'Run4'),
]

# Hann window and RFFT frequencies, computed once
HANN_WINDOW = get_window('hann', WS)
PEAK_FREQ_LOOKUP = np.fft.rfftfreq(WS, d=1/5.0)

# Vectorized feature helpers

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
    # w is already mean-detrended so its mean is 0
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
    
    # Permutation entropy (m=3, delay=1)
    if len(w) >= 3:
        segs = np.lib.stride_tricks.sliding_window_view(w, 3)
        args = np.argsort(segs, axis=1)
        packed = args[:, 0] * 9 + args[:, 1] * 3 + args[:, 2]
        _, counts = np.unique(packed, return_counts=True)
        probs = counts / len(segs)
        f['perm_entropy'] = -np.sum(probs * np.log(probs))
    else:
        f['perm_entropy'] = 0
        
    # PSD features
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

# MS5607 data loading

def load_ms5607_csv(filepath):
    """
    Load an MS5607 long-format CSV and pivot into wide format with columns:
    ts, sensor_id, temperature_C, pressure_Pa
    """
    print(f"  Loading {os.path.basename(filepath)}...", flush=True)
    df = pd.read_csv(filepath, low_memory=False)
    
    df = df[df['event'] == 'sample'].copy()
    
    df['measurement'] = pd.to_numeric(df['measurement'], errors='coerce')
    df['ts'] = pd.to_numeric(df['ts'], errors='coerce')
    df['label'] = pd.to_numeric(df['label'], errors='coerce')
    df = df.dropna(subset=['measurement', 'ts', 'label'])
    
    temp_df = df[df['rail'] == 'temperature_C'][['ts', 'label', 'measurement']].copy()
    temp_df = temp_df.rename(columns={'measurement': 'temperature_C'})
    
    press_df = df[df['rail'] == 'pressure_Pa'][['ts', 'label', 'measurement']].copy()
    press_df = press_df.rename(columns={'measurement': 'pressure_Pa'})
    
    # row counter per (ts, label) to handle duplicate timestamps
    temp_df['_idx'] = temp_df.groupby(['ts', 'label']).cumcount()
    press_df['_idx'] = press_df.groupby(['ts', 'label']).cumcount()
    
    merged = pd.merge(temp_df, press_df, on=['ts', 'label', '_idx'], how='inner')
    merged = merged.drop(columns=['_idx'])
    merged = merged.rename(columns={'label': 'sensor_id'})
    merged['sensor_id'] = merged['sensor_id'].astype(int)
    
    merged = merged.sort_values(['sensor_id', 'ts']).reset_index(drop=True)
    
    print(f"    -> {len(merged)} sample pairs loaded ({merged['sensor_id'].nunique()} sensors)", flush=True)
    return merged

def cache_raw_data():
    print("Caching raw contiguous MS5607 sensor chunks into memory...", flush=True)
    chunks = []
    for d, fn, label in DATASETS:
        p_raw = os.path.join(d, fn)
        df = load_ms5607_csv(p_raw)
        
        for sid in df['sensor_id'].unique():
            s_df = df[df['sensor_id'] == sid].sort_values('ts').copy().reset_index(drop=True)
            if len(s_df) == 0: continue
            
            # Split into contiguous chunks based on timestamp gaps
            s_df['chunk_id'] = (s_df['ts'].diff().fillna(0) > CHUNK_GAP_MS).cumsum()
            
            for cid, chunk in s_df.groupby('chunk_id'):
                if len(chunk) < WS: continue
                chunks.append({
                    'sensor_id': int(sid),
                    'label': label,
                    'temperature_C': chunk['temperature_C'].values,
                    'pressure_Pa': chunk['pressure_Pa'].values
                })
    print(f"Cached {len(chunks)} contiguous chunks in memory successfully.\n", flush=True)
    return chunks

# RAW_CHUNKS is loaded at import time so workers inherit it
RAW_CHUNKS = cache_raw_data()

# Wavelet notch filter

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

# Single evaluation task (executed inside the process pool)

def evaluate_step(temp_step, press_step, defense_type):
    total_samples = 0
    sum_abs_err_t = 0.0
    sum_abs_err_p = 0.0
    sum_sq_err_t = 0.0
    sum_sq_err_p = 0.0
    
    feats = []
    labels = []
    
    for ch in RAW_CHUNKS:
        t_raw = ch['temperature_C']
        p_raw = ch['pressure_Pa']
        
        # defence filter
        if defense_type == 'standalone':
            t_proc = np.round(t_raw / temp_step) * temp_step
            p_proc = np.round(p_raw / press_step) * press_step
        else: # 'wnn_hybrid'
            mu_t = np.mean(t_raw)
            t_filt = wavelet_notch_naive(t_raw - mu_t, 'db4', 4) + mu_t
            t_proc = np.round(t_filt / temp_step) * temp_step
            
            mu_p = np.mean(p_raw)
            p_filt = wavelet_notch_naive(p_raw - mu_p, 'db4', 4) + mu_p
            p_proc = np.round(p_filt / press_step) * press_step
            
        # MAE/MSE statistics
        total_samples += len(t_raw)
        err_t = t_proc - t_raw
        err_p = p_proc - p_raw
        
        sum_abs_err_t += np.sum(np.abs(err_t))
        sum_abs_err_p += np.sum(np.abs(err_p))
        sum_sq_err_t += np.sum(err_t ** 2)
        sum_sq_err_p += np.sum(err_p ** 2)
        
        # features
        for i in range(0, len(t_raw) - WS, SS):
            wp = p_proc[i:i+WS] - np.mean(p_proc[i:i+WS])
            wt = t_proc[i:i+WS] - np.mean(t_proc[i:i+WS])
            
            fp = win_feats_opt(wp)
            ft = win_feats_opt(wt)
            
            combined = {}
            for k, v in fp.items(): combined[f'p_{k}'] = v
            for k, v in ft.items(): combined[f't_{k}'] = v
            
            feats.append(combined)
            labels.append(ch['sensor_id'] - 1) # map 1/2 to 0/1
            
    mae_t = sum_abs_err_t / total_samples
    mae_p = sum_abs_err_p / total_samples
    mse_t = sum_sq_err_t / total_samples
    mse_p = sum_sq_err_p / total_samples
    
    df_feat = pd.DataFrame(feats).fillna(0)
    y = np.array(labels)
    
    X_tr, X_te, y_tr, y_te = train_test_split(df_feat, y, test_size=0.2, stratify=y, random_state=SEED)
    
    clf = RandomForestClassifier(n_estimators=100, min_samples_leaf=2, random_state=SEED, n_jobs=1)
    clf.fit(X_tr, y_tr)
    preds = clf.predict(X_te)
    accuracy = accuracy_score(y_te, preds)
    
    return {
        'temp_step': temp_step,
        'press_step': press_step,
        'defense_type': defense_type,
        'rf_accuracy': accuracy,
        'temp_mae': mae_t,
        'press_mae': mae_p,
        'temp_mse': mse_t,
        'press_mse': mse_p
    }

# Unpacks arguments for pool map
def pool_worker_unpack(args):
    return evaluate_step(*args)

def main():
    print("=========================================================================", flush=True)
    print("MS5607 Extended 2D Quantization Sweep (MAE/MSE, Up to 0.30C & 15.0Pa)", flush=True)
    print("=========================================================================\n", flush=True)
    
    # Grids (identical to the BMP280 sweep)
    temp_steps = np.array([0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30])
    press_steps = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 15.0])
    
    tasks = []
    for dt in temp_steps:
        for dp in press_steps:
            tasks.append((dt, dp, 'standalone'))
            tasks.append((dt, dp, 'wnn_hybrid'))
            
    print(f"Prepared {len(tasks)} parallel tasks for evaluation ({len(temp_steps) * len(press_steps)} grid points x 2 defenses).", flush=True)
    
    # workers: two fewer than the CPU count
    n_cpus = os.cpu_count() or 4
    max_workers = max(1, n_cpus - 2)
    print(f"Commencing execution using {max_workers} parallel workers on CPU...", flush=True)
    
    t0 = time.time()
    results = []
    
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = executor.map(pool_worker_unpack, tasks)
        for i, res in enumerate(futures):
            results.append(res)
            if (i + 1) % 25 == 0 or (i + 1) == len(tasks):
                print(f"  Processed {i+1}/{len(tasks)} evaluations in {time.time() - t0:.1f} seconds...", flush=True)
                
    elapsed = time.time() - t0
    print(f"\nMS5607 extended sweep complete! Total elapsed time: {elapsed:.2f} seconds.", flush=True)
    
    df_res = pd.DataFrame(results)
    out_csv = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ms5607_extended_sweep_results.csv')
    df_res.to_csv(out_csv, index=False)
    print(f"Raw sweep results successfully saved to: {out_csv}", flush=True)
    
if __name__ == '__main__':
    main()
