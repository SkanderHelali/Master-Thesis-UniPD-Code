#!/usr/bin/env python3
import os
import sys
import numpy as np
import pandas as pd
import pywt
from scipy.signal import welch
from scipy.stats import skew, kurtosis, entropy, iqr
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# Directories
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, '..', '..'))
DATA_ROOT = os.environ.get('THESIS_DATA_ROOT', os.path.join(REPO_DIR, 'data'))

DATA_DIR_OLD = os.path.join(DATA_ROOT, '11. Apr', '16-23April', 'data')
DATA_DIR_NEW = os.path.join(DATA_ROOT, '12. May', '21May', 'data')
DATA_DIR_VAR1 = os.path.join(DATA_ROOT, '12. May', '21May', 'data', 'variable_temp')
DATA_DIR_VAR2 = os.path.join(DATA_ROOT, '12. May', '21May', 'data', 'variable_temp', 'newer')

DATA_DIR_FILTERED = os.path.join(SCRIPT_DIR, 'data_filtered')

DATASETS = [
    (DATA_DIR_OLD, 'PT_sensor_data_20260420_161431.csv', 'Apr20'),
    (DATA_DIR_OLD, 'PT2_sensor_data_20260422_013337.csv', 'Apr22'),
    (DATA_DIR_NEW, 'PT_sensor_data_20260517_115847.csv', 'May17'),
    (DATA_DIR_NEW, 'PT_sensor_data_20260518_110101.csv', 'May18'),
    (DATA_DIR_NEW, 'PT_sensor_data_20260519_133101.csv', 'May19'),
    (DATA_DIR_VAR1, 'PT_sensor_data_20260520_115843.csv', 'May20_Var1'),
    (DATA_DIR_VAR2, 'PT_sensor_data_20260520_173022.csv', 'May20_Var2'),
]

SEED = 2107491
CHUNK_GAP_MS = 30000
WS = 256
SS = 128

# CPU only, to avoid CUDA memory faults
device = torch.device("cpu")
print(f"Using device: {device}")

# Math helpers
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
    raw_windows = []
    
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
            raw_windows.append(np.stack([wp, wt])) # Shape (2, WS)
            
    return feats, raw_windows

# CNN
class SensorCNN(nn.Module):
    def __init__(self):
        super(SensorCNN, self).__init__()
        self.conv1 = nn.Conv1d(2, 16, kernel_size=7, stride=1, padding=3)
        self.bn1 = nn.BatchNorm1d(16)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool1d(2)
        
        self.conv2 = nn.Conv1d(16, 32, kernel_size=5, stride=1, padding=2)
        self.bn2 = nn.BatchNorm1d(32)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool1d(2)
        
        self.conv3 = nn.Conv1d(32, 64, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm1d(64)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool1d(2)
        
        # 256 -> 128 -> 64 -> 32
        self.fc1 = nn.Linear(64 * 32, 64)
        self.relu4 = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(64, 1)
        
    def forward(self, x):
        x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
        x = self.pool3(self.relu3(self.bn3(self.conv3(x))))
        x = x.view(x.size(0), -1)
        x = self.relu4(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

def train_cnn(X_train, y_train, X_test, y_test, epochs=12, batch_size=64):
    train_dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32).unsqueeze(1))
    test_dataset = TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.float32).unsqueeze(1))
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    model = SensorCNN().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    best_acc = 0.0
    for epoch in range(epochs):
        model.train()
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            out = model(batch_x)
            loss = criterion(out, batch_y)
            loss.backward()
            optimizer.step()
            
        # Evaluation
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                out = model(batch_x)
                preds = (torch.sigmoid(out) > 0.5).float()
                correct += (preds == batch_y).sum().item()
                total += batch_y.size(0)
        acc = correct / total
        if acc > best_acc:
            best_acc = acc
            
    return best_acc

def main():
    print("Supervised Adversary Evaluation Script")
    print("======================================\n")
    
    # Feature and window extraction
    print("Step 1: Extracting windows and features...")
    
    raw_feats_list_s1, raw_feats_list_s2 = [], []
    raw_ts_list_s1, raw_ts_list_s2 = [], []
    
    filt_feats_list_s1, filt_feats_list_s2 = [], []
    filt_ts_list_s1, filt_ts_list_s2 = [], []
    
    for d, fn, label in DATASETS:
        print(f"  Extracting {label}...")
        
        p_raw = os.path.join(d, fn)
        p_filt = os.path.join(DATA_DIR_FILTERED, fn)
        
        # Raw data
        df_raw = load_csv(p_raw)
        sdata_raw = split_by_sensor_and_chunk(df_raw)
        
        # Filtered data
        df_filt = load_csv(p_filt)
        sdata_filt = split_by_sensor_and_chunk(df_filt)
        
        for sid in [1, 2]:
            # Raw
            f_r, w_r = extract_windows_and_features(sdata_raw[sid], WS, SS)
            if sid == 1:
                raw_feats_list_s1.extend(f_r); raw_ts_list_s1.extend(w_r)
            else:
                raw_feats_list_s2.extend(f_r); raw_ts_list_s2.extend(w_r)
                
            # Filtered
            f_f, w_f = extract_windows_and_features(sdata_filt[sid], WS, SS)
            if sid == 1:
                filt_feats_list_s1.extend(f_f); filt_ts_list_s1.extend(w_f)
            else:
                filt_feats_list_s2.extend(f_f); filt_ts_list_s2.extend(w_f)

    print("\nStep 2: Processing and shaping data...")
    # Raw features
    df_raw_s1 = pd.DataFrame(raw_feats_list_s1)
    df_raw_s2 = pd.DataFrame(raw_feats_list_s2)
    all_raw_cols = df_raw_s1.columns
    df_raw_s1 = df_raw_s1.fillna(0); df_raw_s2 = df_raw_s2.fillna(0)
    
    X_feat_raw = pd.concat([df_raw_s1, df_raw_s2], ignore_index=True)
    y_feat_raw = np.concatenate([np.zeros(len(df_raw_s1)), np.ones(len(df_raw_s2))])
    
    # Filtered features
    df_filt_s1 = pd.DataFrame(filt_feats_list_s1)
    df_filt_s2 = pd.DataFrame(filt_feats_list_s2)
    df_filt_s1 = df_filt_s1.fillna(0); df_filt_s2 = df_filt_s2.fillna(0)
    
    X_feat_filt = pd.concat([df_filt_s1, df_filt_s2], ignore_index=True)
    y_feat_filt = np.concatenate([np.zeros(len(df_filt_s1)), np.ones(len(df_filt_s2))])
    
    # Time series arrays
    X_ts_raw = np.concatenate([np.array(raw_ts_list_s1), np.array(raw_ts_list_s2)], axis=0)
    y_ts_raw = np.concatenate([np.zeros(len(raw_ts_list_s1)), np.ones(len(raw_ts_list_s2))])
    
    X_ts_filt = np.concatenate([np.array(filt_ts_list_s1), np.array(filt_ts_list_s2)], axis=0)
    y_ts_filt = np.concatenate([np.zeros(len(filt_ts_list_s1)), np.ones(len(filt_ts_list_s2))])
    
    print(f"  Total sliding windows extracted: {len(y_feat_raw)}")
    print(f"  Sensor 1 (S1) windows: {len(raw_ts_list_s1)}")
    print(f"  Sensor 2 (S2) windows: {len(raw_ts_list_s2)}")
    
    # feature and label caches
    X_feat_raw.to_pickle(os.path.join(SCRIPT_DIR, 'X_feat_raw.pkl'))
    X_feat_filt.to_pickle(os.path.join(SCRIPT_DIR, 'X_feat_filt.pkl'))
    np.save(os.path.join(SCRIPT_DIR, 'y.npy'), y_feat_raw)
    print("  Saved intermediate datasets for step 3.")
    
    # Random Forest classifier
    print("\nStep 3: Training Random Forest Classifiers...")
    
    # RF on Raw Data
    X_tr_rf_r, X_te_rf_r, y_tr_rf_r, y_te_rf_r = train_test_split(
        X_feat_raw, y_feat_raw, test_size=0.2, stratify=y_feat_raw, random_state=SEED
    )
    clf_rf_raw = RandomForestClassifier(n_estimators=100, min_samples_leaf=2, random_state=SEED, n_jobs=-1)
    clf_rf_raw.fit(X_tr_rf_r, y_tr_rf_r)
    preds_rf_raw = clf_rf_raw.predict(X_te_rf_r)
    acc_rf_raw = accuracy_score(y_te_rf_r, preds_rf_raw)
    
    # RF on Filtered Data
    X_tr_rf_f, X_te_rf_f, y_tr_rf_f, y_te_rf_f = train_test_split(
        X_feat_filt, y_feat_filt, test_size=0.2, stratify=y_feat_filt, random_state=SEED
    )
    clf_rf_filt = RandomForestClassifier(n_estimators=100, min_samples_leaf=2, random_state=SEED, n_jobs=-1)
    clf_rf_filt.fit(X_tr_rf_f, y_tr_rf_f)
    preds_rf_filt = clf_rf_filt.predict(X_te_rf_f)
    acc_rf_filt = accuracy_score(y_te_rf_f, preds_rf_filt)
    
    print(f"  Random Forest Classifier Accuracy (RAW):      {acc_rf_raw * 100:.2f}%")
    print(f"  Random Forest Classifier Accuracy (FILTERED): {acc_rf_filt * 100:.2f}%")
    
    # 1D CNN classifier (PyTorch)
    print("\nStep 4: Training 1D Convolutional Neural Networks...")
    
    # CNN on Raw
    X_tr_cnn_r, X_te_cnn_r, y_tr_cnn_r, y_te_cnn_r = train_test_split(
        X_ts_raw, y_ts_raw, test_size=0.2, stratify=y_ts_raw, random_state=SEED
    )
    acc_cnn_raw = train_cnn(X_tr_cnn_r, y_tr_cnn_r, X_te_cnn_r, y_te_cnn_r, epochs=12, batch_size=64)
    
    # CNN on Filtered
    X_tr_cnn_f, X_te_cnn_f, y_tr_cnn_f, y_te_cnn_f = train_test_split(
        X_ts_filt, y_ts_filt, test_size=0.2, stratify=y_ts_filt, random_state=SEED
    )
    acc_cnn_filt = train_cnn(X_tr_cnn_f, y_tr_cnn_f, X_te_cnn_f, y_te_cnn_f, epochs=12, batch_size=64)
    
    print(f"  1D CNN Classifier Accuracy (RAW):            {acc_cnn_raw * 100:.2f}%")
    print(f"  1D CNN Classifier Accuracy (FILTERED):       {acc_cnn_filt * 100:.2f}%")
    
    # Summary
    print("\n" + "="*70)
    print(f"{'Adversary Model':<25} | {'Raw Accuracy':<15} | {'Filtered Accuracy':<15}")
    print("="*70)
    print(f"{'Random Forest (Features)':<25} | {acc_rf_raw*100:>13.2f}% | {acc_rf_filt*100:>13.2f}%")
    print(f"{'1D CNN (Raw Time-Series)':<25} | {acc_cnn_raw*100:>13.2f}% | {acc_cnn_filt*100:>13.2f}%")
    print("="*70)
    
    with open(os.path.join(SCRIPT_DIR, 'evaluation_summary.txt'), 'w') as sf:
        sf.write("Wavelet Naive Notch Defense: Supervised Evaluation\n")
        sf.write("==================================================\n")
        sf.write(f"Random Forest (Features) RAW:      {acc_rf_raw*100:.2f}%\n")
        sf.write(f"Random Forest (Features) FILTERED: {acc_rf_filt*100:.2f}%\n")
        sf.write(f"1D CNN (Raw TS) RAW:               {acc_cnn_raw*100:.2f}%\n")
        sf.write(f"1D CNN (Raw TS) FILTERED:          {acc_cnn_filt*100:.2f}%\n")
        sf.write("==================================================\n")

if __name__ == '__main__':
    main()
