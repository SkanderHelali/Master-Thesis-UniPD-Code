#!/usr/bin/env python3
"""
check_feature_equivalence.py: are win_feats (reference) and win_feats_opt (sweeps) the same?

The six-configuration table uses the reference `win_feats` (scipy welch / scipy.stats); the
sweeps and the audits use the vectorised `win_feats_opt`. If they differ, the six-config
numbers and the sweep numbers are not on the same feature set.

Both functions are IMPORTED from the scripts that use them, not re-typed here.
"""
import os
import sys
import importlib.util
import warnings
warnings.filterwarnings('ignore')
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd

REPO_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
DATA_ROOT = os.environ.get('THESIS_DATA_ROOT', os.path.join(REPO_DIR, 'data'))


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


SWEEP = load(os.path.join(REPO_DIR, 'pressure_dataset', 'sweeps', 'sweep_quantization_extended.py'),
             'published_sweep')                       # win_feats_opt + RAW_CHUNKS
REF = load(os.path.join(REPO_DIR, 'pressure_dataset', 'six_config', 'train_adversary_hybrid.py'),
           'reference_28may')                         # win_feats (scipy)


def main():
    rng = np.random.RandomState(SWEEP.SEED)
    rows = []
    n_windows = 0
    # real windows from every chunk, both channels, raw and hybrid-defended
    for ch in SWEEP.RAW_CHUNKS:
        t_raw, p_raw = ch['temperature_C'], ch['pressure_Pa']
        mu_t, mu_p = t_raw.mean(), p_raw.mean()
        t_hyb = np.round((SWEEP.wavelet_notch_naive(t_raw - mu_t, 'db4', 4) + mu_t) / 0.25) * 0.25
        p_hyb = np.round((SWEEP.wavelet_notch_naive(p_raw - mu_p, 'db4', 4) + mu_p) / 3.0) * 3.0
        starts = rng.choice(np.arange(0, len(t_raw) - SWEEP.WS, SWEEP.SS), size=min(40, (len(t_raw) - SWEEP.WS) // SWEEP.SS), replace=False)
        for i in starts:
            for tag, sig in (('t_raw', t_raw), ('p_raw', p_raw), ('t_hyb', t_hyb), ('p_hyb', p_hyb)):
                w = sig[i:i + SWEEP.WS] - np.mean(sig[i:i + SWEEP.WS])
                a = SWEEP.win_feats_opt(w)
                b = REF.win_feats(w, fs=5.0)
                n_windows += 1
                for k in set(a) | set(b):
                    va, vb = a.get(k, np.nan), b.get(k, np.nan)
                    rows.append(dict(kind=tag, feature=k, opt=va, ref=vb,
                                     absdiff=abs(va - vb) if np.isfinite(va) and np.isfinite(vb) else np.nan,
                                     nan_opt=not np.isfinite(va), nan_ref=not np.isfinite(vb),
                                     constant=bool(np.ptp(w) == 0)))
    df = pd.DataFrame(rows)
    df['reldiff'] = df.absdiff / np.maximum(np.abs(df.ref), 1e-12)

    pd.set_option('display.width', 200)
    print(f"{n_windows} windows compared\n")
    summ = df.groupby('feature').agg(max_abs=('absdiff', 'max'), max_rel=('reldiff', 'max'),
                                     n_nan_opt=('nan_opt', 'sum'), n_nan_ref=('nan_ref', 'sum'),
                                     n=('absdiff', 'size')).sort_values('max_rel', ascending=False)
    print(summ.to_string())

    # per feature: is the mismatch confined to constant (degenerate) windows?
    bad = df[(df.reldiff > 1e-6) | df.nan_opt | df.nan_ref]
    print(f"\nrows with rel diff > 1e-6 or NaN on either side: {len(bad)} / {len(df)}")
    if len(bad):
        print(bad.groupby(['feature', 'constant']).size().to_string())
        print("\nexamples:")
        print(bad.groupby('feature').head(2)[['kind', 'feature', 'opt', 'ref', 'constant']].to_string())
    df.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'feature_equivalence.csv'), index=False)


if __name__ == '__main__':
    main()
