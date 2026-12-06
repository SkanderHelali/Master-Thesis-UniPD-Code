#!/usr/bin/env python3
import os
import numpy as np
import pandas as pd
import pywt

# Directories
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, '..', '..'))
DATA_ROOT = os.environ.get('THESIS_DATA_ROOT', os.path.join(REPO_DIR, 'data'))

DATA_DIR_OLD = os.path.join(DATA_ROOT, '11. Apr', '16-23April', 'data')
DATA_DIR_NEW = os.path.join(DATA_ROOT, '12. May', '21May', 'data')
DATA_DIR_VAR1 = os.path.join(DATA_ROOT, '12. May', '21May', 'data', 'variable_temp')
DATA_DIR_VAR2 = os.path.join(DATA_ROOT, '12. May', '21May', 'data', 'variable_temp', 'newer')

OUTPUT_DIR = os.path.join(SCRIPT_DIR, 'data_filtered_hybrid_coarse')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Recording sessions: directory, file, label, type
DATASETS = [
    (DATA_DIR_OLD, 'PT_sensor_data_20260420_161431.csv', 'Apr20', 'stable'),
    (DATA_DIR_OLD, 'PT2_sensor_data_20260422_013337.csv', 'Apr22', 'stable'),
    (DATA_DIR_NEW, 'PT_sensor_data_20260517_115847.csv', 'May17', 'stable'),
    (DATA_DIR_NEW, 'PT_sensor_data_20260518_110101.csv', 'May18', 'stable'),
    (DATA_DIR_NEW, 'PT_sensor_data_20260519_133101.csv', 'May19', 'stable'),
    (DATA_DIR_VAR1, 'PT_sensor_data_20260520_115843.csv', 'May20_Var1', 'variable'),
    (DATA_DIR_VAR2, 'PT_sensor_data_20260520_173022.csv', 'May20_Var2', 'variable'),
]

CHUNK_GAP_MS = 30000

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

def filter_chunk_hybrid_coarse(t_raw, p_raw):
    # Wavelet Naive Notch filter
    mu_t = np.mean(t_raw)
    t_demean = t_raw - mu_t
    t_filt = wavelet_notch_naive(t_demean, 'db4', 4)
    t_notch = t_filt + mu_t
    
    mu_p = np.mean(p_raw)
    p_demean = p_raw - mu_p
    p_filt = wavelet_notch_naive(p_demean, 'db4', 4)
    p_notch = p_filt + mu_p
    
    # Coarse quantization (QT: 5 Pa / 0.1 °C)
    # Temperature: round to nearest 0.1 °C
    t_hybrid = np.round(t_notch * 10.0) / 10.0
    # Pressure: round to nearest 5.0 Pa
    p_hybrid = np.round(p_notch / 5.0) * 5.0
    
    return t_hybrid, p_hybrid

def main():
    print("Starting Hybrid Filter (Wavelet + Coarse QT) Data Pipeline...")
    print("=============================================================")
    
    summary_records = []
    
    for d, fn, label, dtype in DATASETS:
        in_path = os.path.join(d, fn)
        out_path = os.path.join(OUTPUT_DIR, fn)
        print(f"\nProcessing {label} ({dtype}): {fn}...")
        
        df = pd.read_csv(in_path, low_memory=False)
        for col in ['timestamp_ms', 'temperature_C', 'pressure_Pa', 'arduino_millis']:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        valid_mask = df['temperature_C'].notna() & df['pressure_Pa'].notna()
        
        t_raw_full = df['temperature_C'].values.copy()
        p_raw_full = df['pressure_Pa'].values.copy()
        
        t_filtered_full = df['temperature_C'].values.copy()
        p_filtered_full = df['pressure_Pa'].values.copy()
        
        for sid in [1, 2]:
            s_mask = (df['sensor_id'] == sid) & valid_mask
            if not s_mask.any():
                continue
            
            s_idx = df[s_mask].sort_values('arduino_millis').index
            s_df = df.loc[s_idx].copy()
            s_df['chunk_id'] = (s_df['arduino_millis'].diff().fillna(0) > CHUNK_GAP_MS).cumsum()
            
            for cid, chunk in s_df.groupby('chunk_id'):
                idx = chunk.index
                t_chunk = chunk['temperature_C'].values
                p_chunk = chunk['pressure_Pa'].values
                
                if len(chunk) < 4:
                    continue
                
                t_hybrid, p_hybrid = filter_chunk_hybrid_coarse(t_chunk, p_chunk)
                t_filtered_full[idx] = t_hybrid
                p_filtered_full[idx] = p_hybrid
        
        df['temperature_C'] = t_filtered_full
        df['pressure_Pa'] = p_filtered_full
        
        # MAE and MSE against the raw signal
        mae_t = np.mean(np.abs(t_filtered_full[valid_mask] - t_raw_full[valid_mask]))
        mae_p = np.mean(np.abs(p_filtered_full[valid_mask] - p_raw_full[valid_mask]))
        mse_t = np.mean((t_filtered_full[valid_mask] - t_raw_full[valid_mask]) ** 2)
        mse_p = np.mean((p_filtered_full[valid_mask] - p_raw_full[valid_mask]) ** 2)
        
        print(f"  Filtered {valid_mask.sum()} samples.")
        print(f"  Hybrid Temperature MAE: {mae_t:.6f} °C | MSE: {mse_t:.9f} °C^2")
        print(f"  Hybrid Pressure MAE:    {mae_p:.4f} Pa  | MSE: {mse_p:.4f} Pa^2")
        
        summary_records.append({
            'file': fn,
            'label': label,
            'samples': int(valid_mask.sum()),
            'mae_t_C': mae_t,
            'mae_p_Pa': mae_p,
            'mse_t_C': mse_t,
            'mse_p_Pa': mse_p
        })
        
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        df.to_csv(out_path, index=False)
        print(f"  Saved hybrid filtered CSV to: {out_path}")
        
    print("\n" + "="*80)
    print("Coarse Hybrid Filtering complete! Summary of MAE & MSE:")
    print("="*80)
    for rec in summary_records:
        print(f"{rec['label']:12s} | T MAE: {rec['mae_t_C']:.6f} °C (MSE: {rec['mse_t_C']:.9f}) | P MAE: {rec['mae_p_Pa']:.4f} Pa (MSE: {rec['mse_p_Pa']:.4f})")
    print("="*80)

if __name__ == '__main__':
    main()
