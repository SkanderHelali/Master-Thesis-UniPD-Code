#!/usr/bin/env python3
"""
Feature importances and per-condition MAE for the six configurations.

1. Feature importances for all 6 configurations
   - Unfiltered, WN, WN+Fine, WN+Coarse: from saved pickle files
   - Standalone Fine, Standalone Coarse: computed fresh from raw data

2. Per-condition MAE values
   - Re-computes filtering from raw CSVs and groups by Stable/Variable
"""
import os
import numpy as np
import pandas as pd
import pywt
from scipy.signal import welch
from scipy.stats import skew, kurtosis, entropy, iqr
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

SEED = 2107491
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, '..', '..'))
DATA_ROOT = os.environ.get('THESIS_DATA_ROOT', os.path.join(REPO_DIR, 'data'))

DATA_DIR_OLD = os.path.join(DATA_ROOT, '11. Apr', '16-23April', 'data')
DATA_DIR_NEW = os.path.join(DATA_ROOT, '12. May', '21May', 'data')
DATA_DIR_VAR1 = os.path.join(DATA_ROOT, '12. May', '21May', 'data', 'variable_temp')
DATA_DIR_VAR2 = os.path.join(DATA_ROOT, '12. May', '21May', 'data', 'variable_temp', 'newer')

DATA_DIR_FILTERED = os.path.join(SCRIPT_DIR, 'data_filtered')
DATA_DIR_HYBRID = os.path.join(SCRIPT_DIR, 'data_filtered_hybrid')
DATA_DIR_COARSE = os.path.join(SCRIPT_DIR, 'data_filtered_hybrid_coarse')

DATASETS = [
    (DATA_DIR_OLD, 'PT_sensor_data_20260420_161431.csv', 'Apr20', 'stable'),
    (DATA_DIR_OLD, 'PT2_sensor_data_20260422_013337.csv', 'Apr22', 'stable'),
    (DATA_DIR_NEW, 'PT_sensor_data_20260517_115847.csv', 'May17', 'stable'),
    (DATA_DIR_NEW, 'PT_sensor_data_20260518_110101.csv', 'May18', 'stable'),
    (DATA_DIR_NEW, 'PT_sensor_data_20260519_133101.csv', 'May19', 'stable'),
    (DATA_DIR_VAR1, 'PT_sensor_data_20260520_115843.csv', 'May20_Var1', 'variable'),
    (DATA_DIR_VAR2, 'PT_sensor_data_20260520_173022.csv', 'May20_Var2', 'variable'),
]

WS = 256
SS = 128
CHUNK_GAP_MS = 30000

# Feature extraction helpers (identical to train_adversary_hybrid.py)

def spectral_entropy_fn(sig, fs=1.0):
    f, P = welch(sig, fs=fs, nperseg=min(len(sig),256))
    s = np.sum(P); return entropy(P/s) if s>0 else 0

def hjorth(sig):
    if len(sig)<3: return 0,0,0
    v0,v1,v2 = np.var(sig), np.var(np.diff(sig)), np.var(np.diff(sig,n=2))
    a=v0; m=np.sqrt(v1/v0) if v0>0 else 0; c=(np.sqrt(v2/v1)/m) if v1>0 and m>0 else 0
    return a,m,c

def win_feats(w, fs=5.0):
    f = {}
    f['std']=np.std(w); f['var']=np.var(w); f['skew']=skew(w)
    f['kurtosis']=kurtosis(w); f['iqr']=iqr(w)
    if len(w)>2: f['autocorr_1']=np.corrcoef(w[:-1],w[1:])[0,1]; f['autocorr_2']=np.corrcoef(w[:-2],w[2:])[0,1]
    else: f['autocorr_1']=f['autocorr_2']=0
    a,m,c=hjorth(w)
    f['hjorth_activity']=a; f['hjorth_mobility']=m; f['hjorth_complexity']=c
    pe_m, delay = 3, 1
    if len(w)>=delay*pe_m:
        perms=[]
        for ii in range(len(w)-delay*(pe_m-1)):
            seg=w[ii:ii+delay*pe_m:delay]; perms.append(tuple(np.argsort(seg)))
        if perms:
            cnts={}
            for pp in perms: cnts[pp]=cnts.get(pp,0)+1
            probs=[cc/len(perms) for cc in cnts.values()]; f['perm_entropy']=entropy(probs)
        else: f['perm_entropy']=0
    else: f['perm_entropy']=0
    f['spectral_entropy']=spectral_entropy_fn(w,fs)
    fr,P=welch(w,fs=fs,nperseg=min(len(w),256)); f['peak_freq']=fr[np.argmax(P)] if len(P)>0 else 0
    try:
        cs=pywt.wavedec(w,'db4',level=min(4,pywt.dwt_max_level(len(w),'db4')))
        for i,cv in enumerate(cs):
            f[f'wavelet_energy_{i}']=np.sum(cv**2)
            cn=np.abs(cv)/np.sum(np.abs(cv)) if np.sum(np.abs(cv))>0 else cv
            f[f'wavelet_entropy_{i}']=entropy(cn)
    except: pass
    return f

def load_csv(filepath):
    df = pd.read_csv(filepath, low_memory=False)
    for c in ['timestamp_ms','temperature_C','pressure_Pa','arduino_millis']:
        if c in df.columns: df[c]=pd.to_numeric(df[c],errors='coerce')
    df=df.dropna(subset=['temperature_C','pressure_Pa']).sort_values('timestamp_ms').reset_index(drop=True)
    return df

def split_by_sensor_and_chunk(df):
    r = {}
    for sid in [1, 2]:
        s = df[df['sensor_id']==sid].copy().sort_values('arduino_millis').reset_index(drop=True)
        s['chunk_id'] = (s['arduino_millis'].diff().fillna(0) > CHUNK_GAP_MS).cumsum()
        r[sid] = s
    return r

def extract_windows_and_features(df_s, ws, ss, fs=5.0):
    feats = []
    for _, ch in df_s.groupby('chunk_id'):
        if len(ch) < ws: continue
        p_raw = ch['pressure_Pa'].values
        t_raw = ch['temperature_C'].values
        for i in range(0, len(ch)-ws, ss):
            wp = p_raw[i:i+ws] - np.mean(p_raw[i:i+ws])
            wt = t_raw[i:i+ws] - np.mean(t_raw[i:i+ws])
            fp = win_feats(wp, fs)
            ft = win_feats(wt, fs)
            combined = {}
            for k,v in fp.items(): combined[f'p_{k}'] = v
            for k,v in ft.items(): combined[f't_{k}'] = v
            feats.append(combined)
    return feats

def get_top_features(X, y, name):
    """Train RF and return top 8 feature importances."""
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    clf = RandomForestClassifier(n_estimators=100, min_samples_leaf=2, random_state=SEED, n_jobs=-1)
    clf.fit(X_tr, y_tr)
    
    importances = clf.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    results = []
    for i in range(8):
        feat_name = X.columns[indices[i]]
        importance = importances[indices[i]]
        results.append((i+1, feat_name, importance*100))
    return results

# Filtering helpers (identical to filter_data*.py)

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

def compute_per_file_mae(raw_path, filtered_path):
    """Compute MAE between raw and filtered for a single file."""
    df_raw = pd.read_csv(raw_path, low_memory=False)
    df_filt = pd.read_csv(filtered_path, low_memory=False)
    
    for col in ['temperature_C', 'pressure_Pa']:
        df_raw[col] = pd.to_numeric(df_raw[col], errors='coerce')
        df_filt[col] = pd.to_numeric(df_filt[col], errors='coerce')
    
    valid = df_raw['temperature_C'].notna() & df_raw['pressure_Pa'].notna()
    
    mae_t = np.mean(np.abs(df_filt.loc[valid, 'temperature_C'].values - df_raw.loc[valid, 'temperature_C'].values))
    mae_p = np.mean(np.abs(df_filt.loc[valid, 'pressure_Pa'].values - df_raw.loc[valid, 'pressure_Pa'].values))
    n_samples = valid.sum()
    
    return mae_t, mae_p, n_samples

def main():
    output_lines = []
    def log(msg):
        print(msg)
        output_lines.append(msg)
    
    log("=" * 80)
    log("Feature importances and per-condition MAE, six configurations")
    log("=" * 80)
    
    # PART 1: Feature importances
    log("\n" + "=" * 80)
    log("PART 1: RF Feature Importances for All 6 Configurations")
    log("=" * 80)
    
    # 1a. Pre-extracted pickles for the 4 main configs
    log("\n--- Loading pre-extracted feature pickles ---")
    X_raw = pd.read_pickle(os.path.join(SCRIPT_DIR, 'X_feat_raw.pkl'))
    X_filt = pd.read_pickle(os.path.join(SCRIPT_DIR, 'X_feat_filt.pkl'))
    X_hyb_fine = pd.read_pickle(os.path.join(SCRIPT_DIR, 'X_feat_hyb_fine.pkl'))
    X_hyb_coarse = pd.read_pickle(os.path.join(SCRIPT_DIR, 'X_feat_hyb_coarse.pkl'))
    y = np.load(os.path.join(SCRIPT_DIR, 'y.npy'))
    log(f"  Loaded {len(y)} samples from pickle files.")
    
    configs_from_pickle = {
        'Unfiltered': X_raw,
        'Wavelet Notch (WN)': X_filt,
        'WN + Fine QT': X_hyb_fine,
        'WN + Coarse QT': X_hyb_coarse,
    }
    
    for name, X in configs_from_pickle.items():
        results = get_top_features(X, y, name)
        log(f"\nTop 8 Features: {name}")
        log("-" * 60)
        for rank, feat, imp in results:
            log(f"  Rank {rank}: {feat:<30} ({imp:.2f}%)")
    
    # 1b. Standalone Fine QT and Coarse QT from raw data
    log("\n--- Computing standalone QT feature importances from raw data ---")
    s1_fine, s2_fine = [], []
    s1_coarse, s2_coarse = [], []
    
    for d, fn, label, dtype in DATASETS:
        log(f"  Processing {label}...")
        p_raw = os.path.join(d, fn)
        df_raw_data = load_csv(p_raw)
        
        # Standalone Fine QT (quantize raw directly)
        df_fine = df_raw_data.copy()
        df_fine['temperature_C'] = np.round(df_fine['temperature_C'] / 0.01) * 0.01
        df_fine['pressure_Pa'] = np.round(df_fine['pressure_Pa'] / 1.0) * 1.0
        sdata_fine = split_by_sensor_and_chunk(df_fine)
        
        # Standalone Coarse QT (quantize raw directly)
        df_coarse = df_raw_data.copy()
        df_coarse['temperature_C'] = np.round(df_coarse['temperature_C'] / 0.1) * 0.1
        df_coarse['pressure_Pa'] = np.round(df_coarse['pressure_Pa'] / 5.0) * 5.0
        sdata_coarse = split_by_sensor_and_chunk(df_coarse)
        
        for sid in [1, 2]:
            f_fine = extract_windows_and_features(sdata_fine[sid], WS, SS)
            f_coarse = extract_windows_and_features(sdata_coarse[sid], WS, SS)
            if sid == 1:
                s1_fine.extend(f_fine)
                s1_coarse.extend(f_coarse)
            else:
                s2_fine.extend(f_fine)
                s2_coarse.extend(f_coarse)
    
    df1_fine = pd.DataFrame(s1_fine).fillna(0)
    df2_fine = pd.DataFrame(s2_fine).fillna(0)
    X_standalone_fine = pd.concat([df1_fine, df2_fine], ignore_index=True)
    y_standalone_fine = np.concatenate([np.zeros(len(df1_fine)), np.ones(len(df2_fine))])
    
    df1_coarse = pd.DataFrame(s1_coarse).fillna(0)
    df2_coarse = pd.DataFrame(s2_coarse).fillna(0)
    X_standalone_coarse = pd.concat([df1_coarse, df2_coarse], ignore_index=True)
    y_standalone_coarse = np.concatenate([np.zeros(len(df1_coarse)), np.ones(len(df2_coarse))])
    
    for name, X, y_data in [
        ('Standalone Fine QT', X_standalone_fine, y_standalone_fine),
        ('Standalone Coarse QT', X_standalone_coarse, y_standalone_coarse),
    ]:
        results = get_top_features(X, y_data, name)
        log(f"\nTop 8 Features: {name}")
        log("-" * 60)
        for rank, feat, imp in results:
            log(f"  Rank {rank}: {feat:<30} ({imp:.2f}%)")
    
    # PART 2: Per-condition MAE values
    log("\n" + "=" * 80)
    log("PART 2: Per-Condition MAE")
    log("=" * 80)
    
    filter_dirs = {
        'Wavelet Notch (WN)': DATA_DIR_FILTERED,
        'WN + Fine QT': DATA_DIR_HYBRID,
        'WN + Coarse QT': DATA_DIR_COARSE,
    }
    
    for filter_name, filter_dir in filter_dirs.items():
        log(f"\n--- {filter_name} ---")
        
        stable_mae_t, stable_mae_p, stable_n = [], [], []
        variable_mae_t, variable_mae_p, variable_n = [], [], []
        
        for d, fn, label, dtype in DATASETS:
            raw_path = os.path.join(d, fn)
            filt_path = os.path.join(filter_dir, fn)
            
            if not os.path.exists(filt_path):
                log(f"  WARNING: {filt_path} not found, skipping.")
                continue
            
            mae_t, mae_p, n = compute_per_file_mae(raw_path, filt_path)
            log(f"  {label:12s} ({dtype:8s}): T_MAE={mae_t:.6f}°C  P_MAE={mae_p:.4f}Pa  (n={n})")
            
            if dtype == 'stable':
                stable_mae_t.append(mae_t * n)
                stable_mae_p.append(mae_p * n)
                stable_n.append(n)
            else:
                variable_mae_t.append(mae_t * n)
                variable_mae_p.append(mae_p * n)
                variable_n.append(n)
        
        # Sample-weighted average MAE per condition
        if stable_n:
            avg_t_stable = sum(stable_mae_t) / sum(stable_n)
            avg_p_stable = sum(stable_mae_p) / sum(stable_n)
            log(f"  STABLE  weighted avg: T_MAE={avg_t_stable:.4f}°C  P_MAE={avg_p_stable:.2f}Pa")
        
        if variable_n:
            avg_t_var = sum(variable_mae_t) / sum(variable_n)
            avg_p_var = sum(variable_mae_p) / sum(variable_n)
            log(f"  VARIABLE weighted avg: T_MAE={avg_t_var:.4f}°C  P_MAE={avg_p_var:.2f}Pa")
    
    # PART 3: reference MAE values
    log("\n" + "=" * 80)
    log("PART 3: Reference MAE Values for Comparison")
    log("=" * 80)
    log("Reference values:")
    log("  WN        Stable:  T_MAE=0.0036°C  P_MAE=1.57Pa")
    log("  WN        Variable: T_MAE=0.0091°C  P_MAE=1.69Pa")
    log("  WN+Fine   Stable:  T_MAE=0.0028°C  P_MAE=1.58Pa")
    log("  WN+Fine   Variable: T_MAE=0.0083°C  P_MAE=1.71Pa")
    log("  WN+Coarse Stable:  T_MAE=0.0252°C  P_MAE=1.96Pa")
    log("  WN+Coarse Variable: T_MAE=0.0294°C  P_MAE=2.07Pa")
    
    log("\n" + "=" * 80)
    log("END OF VERIFICATION")
    log("=" * 80)
    
    out_path = os.path.join(SCRIPT_DIR, 'verification_output.txt')
    with open(out_path, 'w') as f:
        f.write('\n'.join(output_lines) + '\n')
    print(f"\nSaved to: {out_path}")

if __name__ == "__main__":
    main()
