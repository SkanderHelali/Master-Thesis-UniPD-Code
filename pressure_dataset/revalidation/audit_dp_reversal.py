#!/usr/bin/env python3
"""
audit_dp_reversal.py: what does "ensemble averaging reverses additive noise" actually test?

THE PROBLEM WITH THE ENSEMBLE-AVERAGING REVERSAL DEMONSTRATIONS
---------------------------------------------------------------
The ensemble-averaging reversal demonstrations all implement the attack as

    noisy_sum = 0
    for _ in range(M):
        noisy_sum += windows + fresh_noise_draw()
    denoised = noisy_sum / M

i.e. M independent noise draws are added to the SAME clean window and averaged. That is
algebraically `window + N(0, σ²/M)`: the injected noise is shrunk by √M on ONE realisation of
the sensor's intrinsic noise, which is left untouched. A sensor emits each sample once; no
adversary can obtain M re-transmissions of the same 128-sample window with fresh noise. At
M=5000 with σ_T=0.05 °C, σ_eff = 0.0007 °C, i.e. ~1/5 of the sensors' own noise floor
(0.003–0.004 °C): the "recovered" window is simply the clean window. The reversal curves of
those demonstrations therefore show that the fingerprint returns as σ → 0, which is a
tautology, not an attack.

WHAT A REAL ADVERSARY CAN DO
----------------------------
They observe ONE defended stream, each sample carrying ONE noise draw, and may aggregate over
M DISTINCT windows. Two aggregations are possible:

  A. raw-domain averaging: average M consecutive windows sample-wise, then extract features.
     This also averages away the sensor's intrinsic noise realisation — the very thing the
     RF fingerprint (t_wavelet_energy_1 etc.) is made of — so it should NOT recover it.
  B. feature-domain averaging: extract features per window, average the M feature vectors.
     Injected i.i.d. noise adds a (device-independent) constant to variance/PSD-type features;
     the device-specific expectation survives and the estimator variance falls as 1/M. This is
     the valid form of the ensemble-averaging argument, and the one whose M actually matters.

Both are run against a NOISE-TRAINED adversary (the demonstrations above test a clean-trained
model on noisy data, which is weaker than the threat model permits), with leave-one-session-out
over the 7 BMP280 sessions so averaged train and test vectors never share a window.

Attack B is also run against the WNN+QT hybrid at the sweet spot. If the residual
53 % per-window leakage grows with M, "information destruction is permanent" needs qualifying:
what is destroyed stays destroyed, but what is left can still be accumulated.

For completeness attack T reproduces the demonstrations' mechanism inside this pipeline (clean-trained
RF, test windows carrying noise at σ/√M) so its curve can be compared with A and B directly.

All feature extraction and filtering is imported from the sweep modules in pressure_dataset/sweeps/.
Windows here are NON-overlapping (stride = W) so that "M distinct windows" are distinct.
"""
import os
import sys
import time
import json
import math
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
# --sensor BMP280 (default) | MS5607 | LPS22HB. Per-sensor: sweep module,
# the hybrid's Δ_P, and the hybrid's MAE at (0.25, Δ_P) from the extended-sweep CSV.
SENSOR = sys.argv[sys.argv.index('--sensor') + 1] if '--sensor' in sys.argv else 'BMP280'
_PUB = {
    'BMP280':  (os.path.join(REPO_DIR, 'pressure_dataset', 'sweeps', 'sweep_quantization_extended.py'), 3.0, (0.06105246, 1.72173564)),
    'MS5607':  (os.path.join(REPO_DIR, 'pressure_dataset', 'sweeps', 'sweep_ms5607_extended.py'), 4.0, (0.06323, 2.25181)),
    'LPS22HB': (os.path.join(REPO_DIR, 'pressure_dataset', 'sweeps', 'sweep_lps22hb_extended.py'), 2.0, (0.06623, 1.47569)),
}
PUBLISHED, PUB_DP, (HYB_MAE_T, HYB_MAE_P) = _PUB[SENSOR]

_spec = importlib.util.spec_from_file_location("published_sweep", PUBLISHED)
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)

# ε = 0.2 calibration used by every mechanism: σ = Δ_QT / ε
SIGMA_T, SIGMA_P = 0.05, 5.0
# Gaussian noise with the SAME utility cost as the hybrid sweet spot (0.25 °C / 3.0 Pa):
# hybrid MAE from extended_sweep_results.csv is 0.06105 °C / 1.7217 Pa; Gaussian MAE = σ·sqrt(2/π).
UM_T, UM_P = HYB_MAE_T / math.sqrt(2 / math.pi), HYB_MAE_P / math.sqrt(2 / math.pi)
DEFENSES = {
    'clean':             dict(kind='none'),
    'gauss_eps0.2':      dict(kind='gauss',   s_t=SIGMA_T, s_p=SIGMA_P),
    'laplace_eps0.2':    dict(kind='laplace', s_t=SIGMA_T, s_p=SIGMA_P),
    'gauss_eps1.0':      dict(kind='gauss',   s_t=SIGMA_T / 5, s_p=SIGMA_P / 5),   # 5× milder
    'gauss_utilmatched': dict(kind='gauss',   s_t=UM_T, s_p=UM_P),                 # σ_T≈0.077 °C, σ_P≈2.16 Pa
    'hybrid_0.25_3.0':   dict(kind='hybrid',  d_t=0.25, d_p=PUB_DP),   # key kept for the CSV; Δ_P is the sensor's
}
M_RAW = [1, 2, 4, 8, 16, 32, 64]
M_FEAT = [1, 2, 4, 8, 16, 32, 64, 128]
M_TAUT = [1, 10, 100, 1000, 5000]
MAX_GROUPS_PER_CHUNK = 600      # sliding groups are subsampled to this many per (device, chunk)
ABLATE = {'clean', 'hybrid_0.25_3.0'}   # defences for which attack B is also run per channel


def apply_defense(t_raw, p_raw, cfg, rng):
    k = cfg['kind']
    if k == 'none':
        return t_raw.copy(), p_raw.copy()
    if k == 'gauss':
        return t_raw + rng.normal(0, cfg['s_t'], len(t_raw)), p_raw + rng.normal(0, cfg['s_p'], len(p_raw))
    if k == 'laplace':
        return t_raw + rng.laplace(0, cfg['s_t'], len(t_raw)), p_raw + rng.laplace(0, cfg['s_p'], len(p_raw))
    if k == 'hybrid':
        mu_t = np.mean(t_raw); mu_p = np.mean(p_raw)
        t = np.round((P.wavelet_notch_naive(t_raw - mu_t, 'db4', 4) + mu_t) / cfg['d_t']) * cfg['d_t']
        p = np.round((P.wavelet_notch_naive(p_raw - mu_p, 'db4', 4) + mu_p) / cfg['d_p']) * cfg['d_p']
        return t, p
    raise ValueError(k)


def feats_of(wp, wt):
    wp = wp - np.mean(wp); wt = wt - np.mean(wt)
    c = {}
    for k, v in P.win_feats_opt(wp).items(): c[f'p_{k}'] = v
    for k, v in P.win_feats_opt(wt).items(): c[f't_{k}'] = v
    return c


def defended_chunks(cfg, seed):
    """One noise realisation per sample. Returns list of dicts with non-overlapping windows."""
    rng = np.random.RandomState(seed)
    out = []
    for ci, ch in enumerate(P.RAW_CHUNKS):
        t, p = apply_defense(ch['temperature_C'], ch['pressure_Pa'], cfg, rng)
        n = (len(t) - P.WS) // P.WS          # non-overlapping windows, same start rule as the sweeps
        if n < 1:
            continue
        starts = np.arange(0, n * P.WS, P.WS)
        out.append(dict(chunk=ci, device=int(ch['sensor_id']) - 1, session=ch['label'],
                        wt=np.stack([t[i:i + P.WS] for i in starts]),
                        wp=np.stack([p[i:i + P.WS] for i in starts])))
    return out


def group_starts(n, M, mode='sliding'):
    """Groups of M consecutive windows.
    sliding:     stride 1, subsampled to at most MAX_GROUPS_PER_CHUNK (groups overlap heavily).
    independent: stride M (groups share no window) — the count that a binomial CI can use."""
    if n < M:
        return np.array([], dtype=int)
    if mode == 'independent':
        return np.arange(0, n - M + 1, M)
    n_groups = n - M + 1
    stride = max(1, math.ceil(n_groups / MAX_GROUPS_PER_CHUNK))
    return np.arange(0, n_groups, stride)


def random_groups(n, M, rng):
    """Non-consecutive groups: a random permutation of the chunk's windows cut into disjoint
    blocks of M. Same count as 'independent' but the windows in a group are spread over the
    whole chunk, so an accuracy gain with M cannot come from tracking slow drift across
    contiguous time — only from averaging down per-window feature noise."""
    if n < M:
        return []
    perm = rng.permutation(n)
    return [perm[i:i + M] for i in range(0, n - M + 1, M)]


def lso_eval(X, y, groups, seed):
    sessions = np.unique(groups)
    accs, r0s, r1s, n_te, n_correct = [], [], [], [], 0
    for s in sessions:
        te = groups == s
        if te.sum() == 0 or (~te).sum() == 0 or len(np.unique(y[te])) < 2:
            continue
        clf = RandomForestClassifier(n_estimators=100, min_samples_leaf=2, random_state=seed, n_jobs=1)
        clf.fit(X[~te], y[~te])
        pred = clf.predict(X[te])
        accs.append(accuracy_score(y[te], pred)); n_correct += int((pred == y[te]).sum())
        rec = recall_score(y[te], pred, average=None, labels=[0, 1], zero_division=0)
        r0s.append(rec[0]); r1s.append(rec[1]); n_te.append(int(te.sum()))
    accs = np.array(accs)
    n_tot = int(sum(n_te))
    pooled = n_correct / n_tot if n_tot else float('nan')
    return dict(acc_lso_mean=float(accs.mean()), acc_lso_std=float(accs.std(ddof=1)) if len(accs) > 1 else 0.0,
                eff_lso_mean=float(np.mean(np.maximum(accs, 1 - accs))),
                rec0=float(np.mean(r0s)), rec1=float(np.mean(r1s)),
                n_folds=int(len(accs)), n_test_per_fold=float(np.mean(n_te)), n_test_total=n_tot,
                acc_pooled=float(pooled),
                ci95_halfwidth=float(1.96 * math.sqrt(pooled * (1 - pooled) / n_tot)) if n_tot else float('nan'),
                lso_accs=accs.tolist())


def run_defense(name):
    cfg = DEFENSES[name]
    t0 = time.time()
    rows = []
    chunks = defended_chunks(cfg, P.SEED)

    # per-window features once (attack B input, and attack A/B at M=1)
    F = []   # (chunk, device, session, index, feature dict)
    for ch in chunks:
        for j in range(len(ch['wt'])):
            F.append((ch['chunk'], ch['device'], ch['session'], j, feats_of(ch['wp'][j], ch['wt'][j])))
    fdf = pd.DataFrame([f[4] for f in F]).fillna(0)
    fmeta = pd.DataFrame([f[:4] for f in F], columns=['chunk', 'device', 'session', 'idx'])
    cols = list(fdf.columns)
    print(f"[{name}] {len(fdf)} non-overlapping windows featurised ({time.time() - t0:.0f}s)", flush=True)

    # attack B: feature-domain averaging over M consecutive distinct windows
    # sliding groups (trend, many correlated groups) and independent groups (stride M, binomial CI);
    # for ABLATE defences also temperature-only and pressure-only feature subsets.
    t_cols = [i for i, c in enumerate(cols) if c.startswith('t_')]
    p_cols = [i for i, c in enumerate(cols) if c.startswith('p_')]
    subsets = [('all', list(range(len(cols))))]
    if name in ABLATE:
        subsets += [('tOnly', t_cols), ('pOnly', p_cols)]
    rng_groups = np.random.RandomState(P.SEED + 11)
    for mode, label in (('sliding', 'B_feature_avg'), ('independent', 'B_feature_avg_indep'),
                        ('random', 'B_feature_avg_random')):
        for M in M_FEAT:
            Xs, ys, gs = [], [], []
            for (ci, dev, ses), sub in fmeta.groupby(['chunk', 'device', 'session']):
                vals = fdf.loc[sub.index].values
                if mode == 'random':
                    for idx in random_groups(len(vals), M, rng_groups):
                        Xs.append(vals[idx].mean(axis=0)); ys.append(dev); gs.append(ses)
                    continue
                for s0 in group_starts(len(vals), M, mode):
                    Xs.append(vals[s0:s0 + M].mean(axis=0)); ys.append(dev); gs.append(ses)
            if len(ys) < 20:
                continue
            Xs, ys, gs = np.array(Xs), np.array(ys), np.array(gs)
            for sname, idx in subsets:
                r = lso_eval(Xs[:, idx], ys, gs, P.SEED)
                atk = label if sname == 'all' else f'{label}_{sname}'
                rows.append(dict(defense=name, attack=atk, M=M, n_groups=int(len(ys)), **r))
                print(f"[{name}] {atk:26s} M={M:4d} groups={len(ys):5d} acc={r['acc_lso_mean']:.4f}±{r['acc_lso_std']:.4f} "
                      f"pooled={r['acc_pooled']:.4f}±{r['ci95_halfwidth']:.4f} eff={r['eff_lso_mean']:.4f} "
                      f"rec=({r['rec0']:.2f},{r['rec1']:.2f})", flush=True)

    # attack A: raw-domain averaging over M consecutive distinct windows, then features
    for M in M_RAW:
        Xs, ys, gs = [], [], []
        for ch in chunks:
            n = len(ch['wt'])
            for s0 in group_starts(n, M):
                wt = ch['wt'][s0:s0 + M].mean(axis=0); wp = ch['wp'][s0:s0 + M].mean(axis=0)
                Xs.append(feats_of(wp, wt)); ys.append(ch['device']); gs.append(ch['session'])
        if len(ys) < 20:
            continue
        X = pd.DataFrame(Xs).fillna(0).reindex(columns=cols, fill_value=0).values
        r = lso_eval(X, np.array(ys), np.array(gs), P.SEED)
        rows.append(dict(defense=name, attack='A_raw_avg', M=M, n_groups=len(ys), **r))
        print(f"[{name}] A M={M:4d} groups={len(ys):5d} acc={r['acc_lso_mean']:.4f}±{r['acc_lso_std']:.4f} "
              f"eff={r['eff_lso_mean']:.4f} rec=({r['rec0']:.2f},{r['rec1']:.2f})", flush=True)

    # attack T: the demonstrations' mechanism, a clean-trained RF with test windows carrying noise at σ/√M
    if cfg['kind'] in ('gauss', 'laplace'):
        clean = defended_chunks(DEFENSES['clean'], P.SEED)
        Fc, mc = [], []
        for ch in clean:
            for j in range(len(ch['wt'])):
                Fc.append(feats_of(ch['wp'][j], ch['wt'][j])); mc.append((ch['device'], ch['session']))
        Xc = pd.DataFrame(Fc).fillna(0).reindex(columns=cols, fill_value=0).values
        mc = pd.DataFrame(mc, columns=['device', 'session'])
        for M in M_TAUT:
            scaled = dict(cfg); scaled['s_t'] = cfg['s_t'] / math.sqrt(M); scaled['s_p'] = cfg['s_p'] / math.sqrt(M)
            noisy = defended_chunks(scaled, P.SEED + 1)
            Fn, mn = [], []
            for ch in noisy:
                for j in range(len(ch['wt'])):
                    Fn.append(feats_of(ch['wp'][j], ch['wt'][j])); mn.append((ch['device'], ch['session']))
            Xn = pd.DataFrame(Fn).fillna(0).reindex(columns=cols, fill_value=0).values
            mn = pd.DataFrame(mn, columns=['device', 'session'])
            accs, r0s, r1s = [], [], []
            for s in np.unique(mc.session):
                tr = (mc.session != s).values; te = (mn.session == s).values
                clf = RandomForestClassifier(n_estimators=100, min_samples_leaf=2, random_state=P.SEED, n_jobs=1)
                clf.fit(Xc[tr], mc.device.values[tr])
                pred = clf.predict(Xn[te])
                accs.append(accuracy_score(mn.device.values[te], pred))
                rec = recall_score(mn.device.values[te], pred, average=None, labels=[0, 1], zero_division=0)
                r0s.append(rec[0]); r1s.append(rec[1])
            accs = np.array(accs)
            r = dict(acc_lso_mean=float(accs.mean()), acc_lso_std=float(accs.std(ddof=1)),
                     eff_lso_mean=float(np.mean(np.maximum(accs, 1 - accs))),
                     rec0=float(np.mean(r0s)), rec1=float(np.mean(r1s)), n_folds=len(accs),
                     n_test_per_fold=float(te.sum()), lso_accs=accs.tolist())
            rows.append(dict(defense=name, attack='T_published_mechanism', M=M, n_groups=int(len(Xn)),
                             sigma_eff_T=scaled['s_t'], sigma_eff_P=scaled['s_p'], **r))
            print(f"[{name}] T M={M:5d} σ_T,eff={scaled['s_t']:.5f} acc={r['acc_lso_mean']:.4f} "
                  f"eff={r['eff_lso_mean']:.4f} rec=({r['rec0']:.2f},{r['rec1']:.2f})", flush=True)

    print(f"[{name}] done in {time.time() - t0:.0f}s", flush=True)
    return rows


def main():
    names = list(DEFENSES)
    t0 = time.time()
    ctx = mp.get_context('fork')
    with ProcessPoolExecutor(max_workers=len(names), mp_context=ctx) as ex:
        results = list(ex.map(run_defense, names))
    rows = [r for rs in results for r in rs]
    df = pd.DataFrame(rows)
    out = os.path.join(OUT_DIR, 'dp_reversal_audit.csv' if SENSOR == 'BMP280' else f'dp_reversal_audit_{SENSOR}.csv')
    df.to_csv(out, index=False)
    pd.set_option('display.width', 220)
    print("\n" + "=" * 110)
    print(f"ADVERSARY ACCURACY vs M ({SENSOR}, leave-one-session-out, noise-trained RF)")
    print("=" * 110)
    for atk in sorted(df.attack.unique(), key=lambda a: (a[0], a)):
        sub = df[df.attack == atk]
        if sub.empty:
            continue
        print(f"\n--- {atk} (effective accuracy, LSO mean) ---")
        print(sub.pivot(index='M', columns='defense', values='eff_lso_mean').round(4).to_string())
        if 'indep' in atk:
            print(f"--- {atk} (pooled accuracy ± 95 % binomial half-width, independent groups) ---")
            s2 = sub.assign(v=sub.apply(lambda r: f"{r.acc_pooled:.3f}±{r.ci95_halfwidth:.3f}", axis=1))
            print(s2.pivot(index='M', columns='defense', values='v').to_string())
    print(f"\nTotal {time.time() - t0:.0f}s → {out}")


if __name__ == '__main__':
    main()
