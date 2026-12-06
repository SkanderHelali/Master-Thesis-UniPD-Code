#!/usr/bin/env python3
import os
import sys
# Set thread limits for all sub-libraries before importing PyTorch
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
import numpy as np
import pandas as pd
import pywt
from scipy.signal import welch
from scipy.stats import skew, kurtosis, entropy, iqr
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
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
DATA_DIR_HYBRID = os.path.join(SCRIPT_DIR, 'data_filtered_hybrid')
DATA_DIR_COARSE = os.path.join(SCRIPT_DIR, 'data_filtered_hybrid_coarse')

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

# CPU only (the GPU path was unstable), with a fixed thread count to prevent thrashing
device = torch.device("cpu")
torch.set_num_threads(2)
print(f"Using device: {device} with 2 threads")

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
            
            # per-window unit-variance channels for the neural networks
            std_p = np.std(wp)
            std_t = np.std(wt)
            wp_norm = wp / (std_p if std_p > 1e-6 else 1.0)
            wt_norm = wt / (std_t if std_t > 1e-6 else 1.0)
            raw_windows.append(np.stack([wp_norm, wt_norm]))
            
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

# ResNet1D (small residual blocks)
class ResidualBlock(nn.Module):
    def __init__(self, inc, outc, stride=1):
        super().__init__()
        self.conv1 = nn.Conv1d(inc, outc, 5, stride, 2, bias=False)
        self.bn1 = nn.BatchNorm1d(outc)
        self.conv2 = nn.Conv1d(outc, outc, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm1d(outc)
        self.relu = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(0.3)
        self.shortcut = nn.Sequential()
        if stride != 1 or inc != outc:
            self.shortcut = nn.Sequential(
                nn.Conv1d(inc, outc, 1, stride, bias=False),
                nn.BatchNorm1d(outc))
                
    def forward(self, x):
        out = self.drop(self.relu(self.bn1(self.conv1(x))))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.shortcut(x))

class ResNet1D(nn.Module):
    def __init__(self):
        super().__init__()
        self.init_conv = nn.Sequential(
            nn.Conv1d(2, 16, 7, 1, 3, bias=False),
            nn.BatchNorm1d(16), nn.ReLU(inplace=True))
        self.l1 = ResidualBlock(16, 16, 1)
        self.l2 = ResidualBlock(16, 32, 2)
        self.l3 = ResidualBlock(32, 32, 1)
        self.l4 = ResidualBlock(32, 64, 2)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(64, 1)
        
    def forward(self, x):
        x = self.init_conv(x)
        x = self.l4(self.l3(self.l2(self.l1(x))))
        return self.fc(self.pool(x).flatten(1))

# Train loop for the PyTorch models
def train_pytorch_model(model_class, X_train, y_train, X_test, y_test, epochs=30, batch_size=64):
    train_dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32).unsqueeze(1))
    test_dataset = TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.float32).unsqueeze(1))
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    model = model_class().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    best_acc = 0.0
    best_loss = float('inf')
    epochs_no_improve = 0
    patience = 8
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            out = model(batch_x)
            loss = criterion(out, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * batch_x.size(0)
            
        avg_loss = total_loss / len(X_train)
        scheduler.step()
        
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
        
        if (epoch + 1) % 5 == 0 or epoch == 0 or epoch == epochs - 1:
            print(f"    Epoch {epoch+1:02d}/{epochs:02d} | Train Loss: {avg_loss:.4f} | Val Acc: {acc*100:.2f}%")
            
        if acc > best_acc:
            best_acc = acc
            
        if avg_loss < best_loss - 1e-4:
            best_loss = avg_loss
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            
        if epochs_no_improve >= patience:
            print(f"    Early stopping triggered at epoch {epoch+1} due to loss plateau.")
            break
            
    return best_acc

def main():
    print("Expanded Supervised Adversary Evaluation Script (with Hybrid & ResNet)")
    print("===================================================================\n")
    
    # Feature and window extraction
    print("Step 1: Extracting windows and features...")
    
    datasets_s1 = {'raw': [], 'filt': [], 'hyb_fine': [], 'hyb_coarse': []}
    datasets_s2 = {'raw': [], 'filt': [], 'hyb_fine': [], 'hyb_coarse': []}
    ts_s1 = {'raw': [], 'filt': [], 'hyb_fine': [], 'hyb_coarse': []}
    ts_s2 = {'raw': [], 'filt': [], 'hyb_fine': [], 'hyb_coarse': []}
    
    for d, fn, label in DATASETS:
        print(f"  Extracting {label}...")
        
        p_raw = os.path.join(d, fn)
        p_filt = os.path.join(DATA_DIR_FILTERED, fn)
        p_hyb_fine = os.path.join(DATA_DIR_HYBRID, fn)
        p_hyb_coarse = os.path.join(DATA_DIR_COARSE, fn)
        
        df_raw = load_csv(p_raw)
        sdata_raw = split_by_sensor_and_chunk(df_raw)
        
        df_filt = load_csv(p_filt)
        sdata_filt = split_by_sensor_and_chunk(df_filt)
        
        df_hyb_fine = load_csv(p_hyb_fine)
        sdata_hyb_fine = split_by_sensor_and_chunk(df_hyb_fine)
        
        df_hyb_coarse = load_csv(p_hyb_coarse)
        sdata_hyb_coarse = split_by_sensor_and_chunk(df_hyb_coarse)
        
        for sid in [1, 2]:
            # Raw
            f_r, w_r = extract_windows_and_features(sdata_raw[sid], WS, SS)
            if sid == 1:
                datasets_s1['raw'].extend(f_r); ts_s1['raw'].extend(w_r)
            else:
                datasets_s2['raw'].extend(f_r); ts_s2['raw'].extend(w_r)
                
            # Filtered
            f_f, w_f = extract_windows_and_features(sdata_filt[sid], WS, SS)
            if sid == 1:
                datasets_s1['filt'].extend(f_f); ts_s1['filt'].extend(w_f)
            else:
                datasets_s2['filt'].extend(f_f); ts_s2['filt'].extend(w_f)
                
            # Hybrid Fine
            f_hf, w_hf = extract_windows_and_features(sdata_hyb_fine[sid], WS, SS)
            if sid == 1:
                datasets_s1['hyb_fine'].extend(f_hf); ts_s1['hyb_fine'].extend(w_hf)
            else:
                datasets_s2['hyb_fine'].extend(f_hf); ts_s2['hyb_fine'].extend(w_hf)
                
            # Hybrid Coarse
            f_hc, w_hc = extract_windows_and_features(sdata_hyb_coarse[sid], WS, SS)
            if sid == 1:
                datasets_s1['hyb_coarse'].extend(f_hc); ts_s1['hyb_coarse'].extend(w_hc)
            else:
                datasets_s2['hyb_coarse'].extend(f_hc); ts_s2['hyb_coarse'].extend(w_hc)

    print("\nStep 2: Processing and shaping data...")
    
    # feature and label caches
    X_feats = {}
    y_feats = {}
    X_tss = {}
    y_tss = {}
    
    for key in ['raw', 'filt', 'hyb_fine', 'hyb_coarse']:
        df1 = pd.DataFrame(datasets_s1[key]).fillna(0)
        df2 = pd.DataFrame(datasets_s2[key]).fillna(0)
        X_feats[key] = pd.concat([df1, df2], ignore_index=True)
        y_feats[key] = np.concatenate([np.zeros(len(df1)), np.ones(len(df2))])
        
        X_feats[key].to_pickle(os.path.join(SCRIPT_DIR, f'X_feat_{key}.pkl'))
        
        # raw windows for the networks
        X_tss[key] = np.concatenate([np.array(ts_s1[key]), np.array(ts_s2[key])], axis=0)
        y_tss[key] = np.concatenate([np.zeros(len(ts_s1[key])), np.ones(len(ts_s2[key]))])
        
    np.save(os.path.join(SCRIPT_DIR, 'y.npy'), y_feats['raw'])
    print(f"  Total sliding windows: {len(y_feats['raw'])}")
    print("  Saved intermediate datasets for step 4.")
    
    results = {}
    
    for key in ['raw', 'filt', 'hyb_fine', 'hyb_coarse']:
        print(f"\nEvaluating classifiers on: {key.upper()}...")
        results[key] = {}
        
        # Random Forest
        X_tr, X_te, y_tr, y_te = train_test_split(
            X_feats[key], y_feats[key], test_size=0.2, stratify=y_feats[key], random_state=SEED
        )
        clf_rf = RandomForestClassifier(n_estimators=100, min_samples_leaf=2, random_state=SEED, n_jobs=-1)
        clf_rf.fit(X_tr, y_tr)
        preds_rf = clf_rf.predict(X_te)
        results[key]['rf'] = accuracy_score(y_te, preds_rf)
        print(f"  Random Forest Accuracy:      {results[key]['rf']*100:.2f}%")
        
        # 1D CNN
        X_tr_ts, X_te_ts, y_tr_ts, y_te_ts = train_test_split(
            X_tss[key], y_tss[key], test_size=0.2, stratify=y_tss[key], random_state=SEED
        )
        results[key]['cnn'] = train_pytorch_model(SensorCNN, X_tr_ts, y_tr_ts, X_te_ts, y_te_ts, epochs=30, batch_size=64)
        print(f"  1D CNN Accuracy:             {results[key]['cnn']*100:.2f}%")
        
        # 1D ResNet
        results[key]['resnet'] = train_pytorch_model(ResNet1D, X_tr_ts, y_tr_ts, X_te_ts, y_te_ts, epochs=25, batch_size=64)
        print(f"  1D ResNet Accuracy:          {results[key]['resnet']*100:.2f}%")
        
    # Summary
    print("\n" + "="*110)
    print(f"{'Adversary Model':<25} | {'Raw Data':<15} | {'Filtered Data':<15} | {'Hybrid (Fine)':<18} | {'Hybrid (Coarse)':<18}")
    print("="*110)
    print(f"{'Random Forest (Features)':<25} | {results['raw']['rf']*100:>13.2f}% | {results['filt']['rf']*100:>13.2f}% | {results['hyb_fine']['rf']*100:>16.2f}% | {results['hyb_coarse']['rf']*100:>16.2f}%")
    print(f"{'1D CNN (Raw Time-Series)':<25} | {results['raw']['cnn']*100:>13.2f}% | {results['filt']['cnn']*100:>13.2f}% | {results['hyb_fine']['cnn']*100:>16.2f}% | {results['hyb_coarse']['cnn']*100:>16.2f}%")
    print(f"{'1D ResNet (Raw TS)':<25} | {results['raw']['resnet']*100:>13.2f}% | {results['filt']['resnet']*100:>13.2f}% | {results['hyb_fine']['resnet']*100:>16.2f}% | {results['hyb_coarse']['resnet']*100:>16.2f}%")
    print("="*110)
    
    with open(os.path.join(SCRIPT_DIR, 'evaluation_summary_expanded.txt'), 'w') as sf:
        sf.write("Wavelet Naive Notch & Hybrid (Fine/Coarse QT) Defense Evaluation\n")
        sf.write("===================================================================\n")
        sf.write(f"RF (Raw):          {results['raw']['rf']*100:.2f}%\n")
        sf.write(f"RF (Filtered):     {results['filt']['rf']*100:.2f}%\n")
        sf.write(f"RF (Hybrid Fine):  {results['hyb_fine']['rf']*100:.2f}%\n")
        sf.write(f"RF (Hybrid Coarse):{results['hyb_coarse']['rf']*100:.2f}%\n")
        sf.write("-------------------------------------------------------------------\n")
        sf.write(f"CNN (Raw):          {results['raw']['cnn']*100:.2f}%\n")
        sf.write(f"CNN (Filtered):     {results['filt']['cnn']*100:.2f}%\n")
        sf.write(f"CNN (Hybrid Fine):  {results['hyb_fine']['cnn']*100:.2f}%\n")
        sf.write(f"CNN (Hybrid Coarse):{results['hyb_coarse']['cnn']*100:.2f}%\n")
        sf.write("-------------------------------------------------------------------\n")
        sf.write(f"ResNet (Raw):          {results['raw']['resnet']*100:.2f}%\n")
        sf.write(f"ResNet (Filtered):     {results['filt']['resnet']*100:.2f}%\n")
        sf.write(f"ResNet (Hybrid Fine):  {results['hyb_fine']['resnet']*100:.2f}%\n")
        sf.write(f"ResNet (Hybrid Coarse):{results['hyb_coarse']['resnet']*100:.2f}%\n")
        sf.write("===================================================================\n")

if __name__ == '__main__':
    main()
