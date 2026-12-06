#!/usr/bin/env python3
"""
audit_temporal_position.py: why is the chronological split EASIER than random?

`audit_split_methodology.py` shows that holding out the last
20% of each recording gives HIGHER adversary accuracy than a random split
(e.g. unfiltered standalone 0.855 chrono vs 0.807 random). Overlap leakage should push
the other way. Two candidate explanations:

  H1 "thermal settling": the fingerprint is more separable LATE in a recording. Early
     windows contain warm-up/thermal transient that swamps the intrinsic noise
     signature; by steady state the per-unit noise character dominates. Then the last
     20% is simply the easiest slice to classify, and the comparison to a random split
     (which averages over all positions) is apples-to-oranges.

  H2 "overlap leakage is negligible here": if so, chronological ≈ random, and the
     observed gap must come from something else.

Test: hold out the FIRST 20%, the MIDDLE 20% and the LAST 20% of each chunk, training
on the complementary windows each time. Under H1, accuracy rises monotonically with
the held-out slice's position in the recording.

Also isolates pure overlap leakage with a GUARD BAND: random split, but every test
window that shares raw samples with a training window is dropped. With WS=256/SS=128
consecutive windows overlap by 50%, so a guard of 1 window on each side removes all
shared samples. Comparing guarded vs unguarded random split measures the leakage
directly, with temporal position held constant.
"""
import os, sys, time, importlib.util, warnings
warnings.filterwarnings('ignore')
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from concurrent.futures import ProcessPoolExecutor

REPO_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
DATA_ROOT = os.environ.get('THESIS_DATA_ROOT', os.path.join(REPO_DIR, 'data'))
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, OUT_DIR)

_spec = importlib.util.spec_from_file_location(
    "published_sweep",
    os.path.join(REPO_DIR, 'pressure_dataset', 'sweeps', 'sweep_quantization_extended.py'))
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)

_af = importlib.util.spec_from_file_location(
    "audit_split", os.path.join(OUT_DIR, 'audit_split_methodology.py'))


def build(temp_step, press_step, defense_type):
    """Same feature loop as the sweep, tracking position-within-chunk."""
    feats, labels, pos, chunk_ids = [], [], [], []
    for ci, ch in enumerate(P.RAW_CHUNKS):
        t_raw, p_raw = ch['temperature_C'], ch['pressure_Pa']
        if defense_type == 'standalone':
            t_proc = np.round(t_raw / temp_step) * temp_step
            p_proc = np.round(p_raw / press_step) * press_step
        else:
            mu_t = np.mean(t_raw)
            t_proc = np.round((P.wavelet_notch_naive(t_raw - mu_t, 'db4', 4) + mu_t) / temp_step) * temp_step
            mu_p = np.mean(p_raw)
            p_proc = np.round((P.wavelet_notch_naive(p_raw - mu_p, 'db4', 4) + mu_p) / press_step) * press_step

        idxs = list(range(0, len(t_raw) - P.WS, P.SS))
        for k, i in enumerate(idxs):
            wp = p_proc[i:i+P.WS] - np.mean(p_proc[i:i+P.WS])
            wt = t_proc[i:i+P.WS] - np.mean(t_proc[i:i+P.WS])
            c = {}
            for kk, v in P.win_feats_opt(wp).items(): c[f'p_{kk}'] = v
            for kk, v in P.win_feats_opt(wt).items(): c[f't_{kk}'] = v
            feats.append(c); labels.append(ch['sensor_id'] - 1)
            pos.append(k / max(1, len(idxs))); chunk_ids.append(ci)
    return (pd.DataFrame(feats).fillna(0), np.array(labels),
            np.array(pos), np.array(chunk_ids))


def acc(X, y, tr, te):
    clf = RandomForestClassifier(n_estimators=100, min_samples_leaf=2,
                                 random_state=P.SEED, n_jobs=1)
    clf.fit(X[tr], y[tr])
    return accuracy_score(y[te], clf.predict(X[te]))


def run(args):
    temp_step, press_step, defense = args
    X, y, pos, cid = build(temp_step, press_step, defense)
    out = dict(temp_step=temp_step, press_step=press_step, defense_type=defense)

    # positional slices
    for name, lo, hi in [('first20', 0.0, 0.2), ('middle20', 0.4, 0.6), ('last20', 0.8, 1.0)]:
        te = (pos >= lo) & (pos < hi)
        out[f'acc_{name}'] = acc(X, y, ~te, te)

    # guard-band leakage isolation, at fixed temporal position (random draw)
    rng = np.random.RandomState(P.SEED)
    te_mask = np.zeros(len(y), bool)
    te_mask[rng.choice(len(y), size=int(0.2 * len(y)), replace=False)] = True
    out['acc_random_unguarded'] = acc(X, y, ~te_mask, te_mask)
    # drop train windows within 1 index of a test window in the same chunk
    tr_mask = ~te_mask.copy()
    te_idx = np.where(te_mask)[0]
    neigh = set()
    for i in te_idx:
        for d in (-1, 1):
            j = i + d
            if 0 <= j < len(y) and cid[j] == cid[i]:
                neigh.add(j)
    guard = np.array(sorted(neigh - set(te_idx.tolist())), dtype=int)
    tr_mask[guard] = False
    out['acc_random_guarded'] = acc(X, y, tr_mask, te_mask)
    out['n_guard_dropped'] = int(len(guard))
    print(f"  {defense:11s} dT={temp_step} dP={press_step}: "
          f"first={out['acc_first20']:.4f} mid={out['acc_middle20']:.4f} last={out['acc_last20']:.4f} | "
          f"unguarded={out['acc_random_unguarded']:.4f} guarded={out['acc_random_guarded']:.4f}", flush=True)
    return out


def main():
    tasks = [(0.01, 1.0, 'standalone'), (0.01, 1.0, 'wnn_hybrid'),
             (0.25, 3.0, 'standalone'), (0.25, 3.0, 'wnn_hybrid')]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(len(tasks), (os.cpu_count() or 4) - 2)) as ex:
        res = list(ex.map(run, tasks))
    df = pd.DataFrame(res)
    df.to_csv(os.path.join(OUT_DIR, 'temporal_position_results.csv'), index=False)
    pd.set_option('display.width', 200)
    print("\n" + "=" * 96)
    print("H1 thermal settling: does separability rise with position in the recording?")
    print("=" * 96)
    print(df[['defense_type', 'temp_step', 'press_step', 'acc_first20', 'acc_middle20',
              'acc_last20']].to_string(index=False))
    print("\n" + "=" * 96)
    print("Overlap leakage, temporal position held constant (guard band removes shared samples)")
    print("=" * 96)
    print(df[['defense_type', 'temp_step', 'press_step', 'acc_random_unguarded',
              'acc_random_guarded', 'n_guard_dropped']].to_string(index=False))
    print(f"\nTotal {time.time()-t0:.0f}s")


if __name__ == '__main__':
    main()
