#!/usr/bin/env python3
"""
ms5607_compensation_branch.py: is the MS5607 fingerprint in the silicon or in the arithmetic?

Facts from the raw CSVs (9. Feb/19Feb/ms5607/output*.csv):

  * unit 2 reads 2.6–3.0 °C colder than unit 1 in every one of the four runs;
  * unit 2 is below 20 °C in 100 % of samples, unit 1 above 20 °C in 71–100 %;
  * the logger (acquisition/pressure_pi_loggers/MS5607_noise_log.py::compensate) applies the datasheet's
    second-order correction only when TEMP < 20 °C — i.e. to unit 2 always and to unit 1 rarely;
  * that correction uses the MS5611 coefficients (OFF2 = 5/2·(TEMP−2000)², SENS2 = 5/4·(TEMP−2000)²),
    not the MS5607 ones (61/16 and 2). It is applied asymmetrically either way;
  * the six PROM coefficients differ by 15–20 % between units (C1 43725 vs 36425, C3 27482 vs 22874);
  * the logger stored the raw ADC words D1 (pressure) and D2 (temperature) for every sample.

So the compensated outputs the sweeps were run on are produced by different arithmetic for the
two units. This script recomputes both units' (T, P) from D1/D2 under several compensation
variants and re-runs the MS5607 sweep pipeline (imported from pressure_dataset/sweeps/sweep_ms5607_extended.py)
at the near-unfiltered cell and at the sweet spot:

  logged           — the logger's own formula, integer arithmetic reproduced exactly
                     (control: must match the CSV's temperature_C / pressure_Pa and the sweep)
  first_order      — no second-order branch for either unit
  second_order_all — the (MS5611-coefficient) second-order branch forced on both units
  ms5607_2nd_order — the datasheet-correct MS5607 second-order branch, applied where TEMP < 20 °C
  raw_adc          — features straight from D1 / D2 counts (scale-confounded by C1/C3; reported
                     for completeness, not as a fair comparison)

If the sweet-spot accuracy stays at ~62 % under first_order and second_order_all, the branch
asymmetry is not the residual's cause. If it falls toward the BMP280/LPS22HB level, it is.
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
from sklearn.model_selection import train_test_split, GroupKFold
from sklearn.metrics import accuracy_score, recall_score

REPO_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
DATA_ROOT = os.environ.get('THESIS_DATA_ROOT', os.path.join(REPO_DIR, 'data'))
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
MS_DIR = os.path.join(DATA_ROOT, '9. Feb', '19Feb', 'ms5607')
FILES = [('output.csv', 'Run1'), ('output2.csv', 'Run2'), ('output3.csv', 'Run3'), ('output4.csv', 'Run4')]

_spec = importlib.util.spec_from_file_location(
    "published_ms5607", os.path.join(REPO_DIR, 'pressure_dataset', 'sweeps', 'sweep_ms5607_extended.py'))
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)          # win_feats_opt, wavelet_notch_naive, WS, SS, SEED, CHUNK_GAP_MS, RAW_CHUNKS
PUB = pd.read_csv(os.path.join(REPO_DIR, 'pressure_dataset', 'sweeps', 'ms5607_extended_sweep_results.csv'))


# The logger's compensate(), copied verbatim from acquisition/pressure_pi_loggers/MS5607_noise_log.py
# (it imports smbus2, so it cannot be imported off the Pi), parameterised by variant.
def compensate(D2, D1, cal, variant):
    C1, C2, C3, C4, C5, C6 = cal
    dT = D2 - (C5 * 256)
    TEMP = 2000 + int((dT * C6) / 8388608)
    OFF = (C2 * 131072) + int((C4 * dT) / 64)          # MODEL = 'MS5607' branch of the logger
    SENS = (C1 * 65536) + int((C3 * dT) / 128)
    apply_2nd = (variant == 'logged' and TEMP < 2000) or variant == 'second_order_all' \
        or (variant == 'ms5607_2nd_order' and TEMP < 2000)
    if apply_2nd:
        T2 = int((dT ** 2) / 2147483648)
        if variant == 'ms5607_2nd_order':               # MS5607-02BA03 datasheet coefficients
            OFF2 = 61 * ((TEMP - 2000) ** 2) // 16
            SENS2 = 2 * ((TEMP - 2000) ** 2)
        else:                                           # what the logger actually did (MS5611 coefficients)
            OFF2 = 5 * ((TEMP - 2000) ** 2) // 2
            SENS2 = 5 * ((TEMP - 2000) ** 2) // 4
        if TEMP < -1500:
            OFF2 = OFF2 + 7 * ((TEMP + 1500) ** 2)
            SENS2 = SENS2 + 11 * ((TEMP + 1500) ** 2) // 2
        TEMP = TEMP - T2
        OFF = OFF - OFF2
        SENS = SENS - SENS2
    P_raw = (int((D1 * SENS) / 2097152) - OFF) // 32768
    return float(TEMP) / 100.0, float(P_raw)


compensate_vec = np.vectorize(compensate, excluded=[2, 3], otypes=[float, float])


def load_raw():
    """Per file, per unit: aligned (ts, D2, D1, logged T, logged P) plus PROM coefficients."""
    out = []
    for fn, run in FILES:
        df = pd.read_csv(os.path.join(MS_DIR, fn), low_memory=False,
                         usecols=['ts', 'label', 'rail', 'measurement', 'event'])
        cal = {}
        for lab in (1, 2):
            c = df[(df.event == 'calibration') & (df.label == lab)].set_index('rail')['measurement']
            cal[lab] = tuple(int(c[k]) for k in ['C1', 'C2', 'C3', 'C4', 'C5', 'C6'])
        raw = df[df.event == 'raw'].copy(); raw['measurement'] = pd.to_numeric(raw.measurement, errors='coerce')
        smp = df[df.event == 'sample'].copy(); smp['measurement'] = pd.to_numeric(smp.measurement, errors='coerce')
        for lab in (1, 2):
            r = raw[raw.label == lab]; s = smp[smp.label == lab]
            d2 = r[r.rail == 'raw_adc_temp'][['ts', 'measurement']].rename(columns={'measurement': 'D2'})
            d1 = r[r.rail == 'raw_adc_press'][['ts', 'measurement']].rename(columns={'measurement': 'D1'})
            t = s[s.rail == 'temperature_C'][['ts', 'measurement']].rename(columns={'measurement': 'T_log'})
            p = s[s.rail == 'pressure_Pa'][['ts', 'measurement']].rename(columns={'measurement': 'P_log'})
            for d in (d2, d1, t, p):
                d['_i'] = d.groupby('ts').cumcount()
            m = d2.merge(d1, on=['ts', '_i']).merge(t, on=['ts', '_i']).merge(p, on=['ts', '_i']).drop(columns='_i')
            m = m.dropna().sort_values('ts').reset_index(drop=True)
            out.append(dict(run=run, unit=lab, cal=cal[lab], ts=m.ts.values.astype(np.int64),
                            D2=m.D2.values.astype(np.int64), D1=m.D1.values.astype(np.int64),
                            T_log=m.T_log.values, P_log=m.P_log.values))
            print(f"  {run} unit {lab}: {len(m)} aligned raw/sample rows, PROM={cal[lab]}", flush=True)
    return out


def chunks_for_variant(units, variant):
    """Rebuild RAW_CHUNKS-shaped list for a compensation variant (same chunking as the sweep)."""
    chunks, checks = [], []
    for u in units:
        if variant == 'raw_adc':
            T, Pp = u['D2'].astype(float), u['D1'].astype(float)
        else:
            T, Pp = compensate_vec(u['D2'], u['D1'], u['cal'], variant)
        if variant == 'logged':
            checks.append(dict(run=u['run'], unit=u['unit'],
                               max_abs_dT=float(np.max(np.abs(T - u['T_log']))),
                               max_abs_dP=float(np.max(np.abs(Pp - u['P_log']))),
                               frac_T_exact=float(np.mean(np.abs(T - u['T_log']) < 1e-9)),
                               frac_P_exact=float(np.mean(np.abs(Pp - u['P_log']) < 1e-9))))
        cid = (np.diff(u['ts'], prepend=u['ts'][0]) > P.CHUNK_GAP_MS).cumsum()
        for c in np.unique(cid):
            m = cid == c
            if m.sum() < P.WS:
                continue
            chunks.append(dict(sensor_id=u['unit'], label=u['run'], temperature_C=T[m], pressure_Pa=Pp[m]))
    return chunks, checks


def features(chunks, temp_step, press_step, defense):
    feats, labels, groups = [], [], []
    for ch in chunks:
        t_raw, p_raw = ch['temperature_C'], ch['pressure_Pa']
        if defense == 'standalone':
            t_proc = np.round(t_raw / temp_step) * temp_step
            p_proc = np.round(p_raw / press_step) * press_step
        else:
            mu_t, mu_p = np.mean(t_raw), np.mean(p_raw)
            t_proc = np.round((P.wavelet_notch_naive(t_raw - mu_t, 'db4', 4) + mu_t) / temp_step) * temp_step
            p_proc = np.round((P.wavelet_notch_naive(p_raw - mu_p, 'db4', 4) + mu_p) / press_step) * press_step
        for i in range(0, len(t_raw) - P.WS, P.SS):
            wp = p_proc[i:i + P.WS] - np.mean(p_proc[i:i + P.WS])
            wt = t_proc[i:i + P.WS] - np.mean(t_proc[i:i + P.WS])
            c = {}
            for k, v in P.win_feats_opt(wp).items(): c[f'p_{k}'] = v
            for k, v in P.win_feats_opt(wt).items(): c[f't_{k}'] = v
            feats.append(c); labels.append(ch['sensor_id'] - 1); groups.append(ch['label'])
    return pd.DataFrame(feats).fillna(0), np.array(labels), np.array(groups)


def fit(X_tr, y_tr, X_te, y_te, seed):
    clf = RandomForestClassifier(n_estimators=100, min_samples_leaf=2, random_state=seed, n_jobs=1).fit(X_tr, y_tr)
    pred = clf.predict(X_te)
    rec = recall_score(y_te, pred, average=None, labels=[0, 1], zero_division=0)
    return accuracy_score(y_te, pred), rec[0], rec[1]


CELLS = [(0.01, 1.0, 'standalone', 'near-unfiltered'), (0.25, 4.0, 'wnn_hybrid', 'published sweet spot'),
         (0.25, 4.0, 'standalone', 'standalone at sweet-spot steps')]
UNITS = None


def run_variant(variant):
    chunks, checks = chunks_for_variant(UNITS, variant)
    rows = []
    for dt, dp, defense, note in CELLS:
        if variant == 'raw_adc' and not (dt == 0.01 and dp == 1.0 and defense == 'standalone'):
            # counts are not °C / Pa; only the unquantised cell is meaningful (Δ=0.01 / 1.0 on integer counts is a no-op)
            continue
        X, y, g = features(chunks, dt, dp, defense)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=P.SEED)
        acc, r0, r1 = fit(X_tr, y_tr, X_te, y_te, P.SEED)
        accs = []
        for k in range(1, 5):
            s = P.SEED + 7919 * k
            a_tr, a_te, b_tr, b_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=s)
            accs.append(fit(a_tr, b_tr, a_te, b_te, s)[0])
        lso = [fit(X.iloc[a], y[a], X.iloc[b], y[b], P.SEED)[0] for a, b in GroupKFold(n_splits=4).split(X, y, g)]
        pub = PUB[(np.isclose(PUB.temp_step, dt)) & (np.isclose(PUB.press_step, dp)) & (PUB.defense_type == defense)]
        rows.append(dict(variant=variant, cell=note, temp_step=dt, press_step=dp, defense=defense, n_windows=len(y),
                         acc_control=acc, rec0=r0, rec1=r1, acc_published=float(pub.rf_accuracy.iloc[0]),
                         acc_seed_mean=float(np.mean(accs)), acc_seed_std=float(np.std(accs, ddof=1)),
                         acc_lso_mean=float(np.mean(lso)), acc_lso_std=float(np.std(lso, ddof=1)), lso=lso))
        print(f"  [{variant:17s}] {note:32s} ctrl={acc:.4f} pub={float(pub.rf_accuracy.iloc[0]):.4f} "
              f"seeds={np.mean(accs):.4f}±{np.std(accs, ddof=1):.4f} lso={np.mean(lso):.4f}±{np.std(lso, ddof=1):.4f} "
              f"rec=({r0:.2f},{r1:.2f})", flush=True)
    return rows, checks


def main():
    global UNITS
    t0 = time.time()
    print("Loading raw ADC + logged values ...", flush=True)
    UNITS = load_raw()
    variants = ['logged', 'first_order', 'second_order_all', 'ms5607_2nd_order', 'raw_adc']
    ctx = mp.get_context('fork')
    with ProcessPoolExecutor(max_workers=len(variants), mp_context=ctx) as ex:
        res = list(ex.map(run_variant, variants))
    rows = [r for rs, _ in res for r in rs]
    checks = [c for _, cs in res for c in cs]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, 'ms5607_compensation_branch.csv'), index=False)
    pd.set_option('display.width', 220)
    print("\n=== formula check: recomputed 'logged' variant vs CSV ===")
    print(pd.DataFrame(checks).to_string(index=False))
    print("\n=== accuracy by compensation variant ===")
    print(df[['variant', 'cell', 'acc_control', 'acc_published', 'acc_seed_mean', 'acc_seed_std',
              'acc_lso_mean', 'acc_lso_std', 'rec0', 'rec1']].round(4).to_string(index=False))
    print(f"\nTotal {time.time() - t0:.0f}s")


if __name__ == '__main__':
    main()
