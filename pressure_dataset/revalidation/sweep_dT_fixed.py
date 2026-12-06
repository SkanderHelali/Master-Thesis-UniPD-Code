#!/usr/bin/env python3
"""
sweep_dT_fixed.py: the Δ_T axis with the flat-window rounding leak closed

On a flat quantized window (all 256 values equal to one float
v = k·Δ) `np.mean` is exact only when Δ is a dyadic rational. Otherwise the demeaned window is a
constant rounding residue −v·δ(v) ≈ 1e-15 whose magnitude depends on the absolute level v, and
the random forest splits on it — the two units' static temperature offset leaks through the
demeaning. Δ_T = 0.25 °C is the only dyadic temperature step on the sweep grid, which is
why it appears as a universal sweet spot there.

The fix here: a window whose quantized values are all identical is treated as exactly
constant (demeaned window = zeros) BEFORE feature extraction, for both channels. Nothing else
changes; everything is still imported from the sweep module through
revalidate_sweeps_multiseed (the pipeline WITHOUT the fix is recorded alongside, so the
effect of the fix is measured cell by cell).

Grid: hybrid at the sweep Δ_P; Δ_T = 0.05, 0.10, 0.15 … 0.35 (0.01 steps from 0.15), plus
standalone at 0.10 / 0.25 for reference. 4 seeds + leave-session-out per cell.
"""
import os
import sys
import json
import time
import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, OUT_DIR)
import revalidate_sweeps_multiseed as R

PUB_DP = {'BMP280': 3.0, 'MS5607': 4.0, 'LPS22HB': 2.0}
DT_GRID = [0.05, 0.10, 0.12] + [round(0.15 + 0.01 * k, 2) for k in range(21)]
_build_published = R.build_features


def build_features_fixed(temp_step, press_step, defense_type):
    """The sweeps' feature loop with the flat-window guard."""
    P = R.P
    feats, labels, groups = [], [], []
    tot = 0
    sae_t = sae_p = sse_t = sse_p = 0.0
    const_t = {1: 0, 2: 0}; const_p = {1: 0, 2: 0}; n_dev = {1: 0, 2: 0}
    for ch in P.RAW_CHUNKS:
        t_raw = ch['temperature_C']; p_raw = ch['pressure_Pa']
        if defense_type == 'standalone':
            t_proc = np.round(t_raw / temp_step) * temp_step
            p_proc = np.round(p_raw / press_step) * press_step
        else:
            mu_t = np.mean(t_raw)
            t_proc = np.round((P.wavelet_notch_naive(t_raw - mu_t, 'db4', 4) + mu_t) / temp_step) * temp_step
            mu_p = np.mean(p_raw)
            p_proc = np.round((P.wavelet_notch_naive(p_raw - mu_p, 'db4', 4) + mu_p) / press_step) * press_step
        tot += len(t_raw)
        e_t, e_p = t_proc - t_raw, p_proc - p_raw
        sae_t += np.sum(np.abs(e_t)); sae_p += np.sum(np.abs(e_p))
        sse_t += np.sum(e_t ** 2);    sse_p += np.sum(e_p ** 2)
        sid = int(ch['sensor_id'])
        for i in range(0, len(t_raw) - P.WS, P.SS):
            qp = p_proc[i:i + P.WS]; qt = t_proc[i:i + P.WS]
            # the fix: an exactly flat quantized window is exactly zero after demeaning
            wp = np.zeros(P.WS) if np.ptp(qp) == 0 else qp - np.mean(qp)
            wt = np.zeros(P.WS) if np.ptp(qt) == 0 else qt - np.mean(qt)
            combined = {}
            for k, v in P.win_feats_opt(wp).items(): combined[f'p_{k}'] = v
            for k, v in P.win_feats_opt(wt).items(): combined[f't_{k}'] = v
            feats.append(combined); labels.append(sid - 1); groups.append(ch['label'])
            n_dev[sid] += 1
            if np.ptp(qt) == 0: const_t[sid] += 1
            if np.ptp(qp) == 0: const_p[sid] += 1
    X = pd.DataFrame(feats).fillna(0)
    utility = dict(temp_mae=sae_t / tot, press_mae=sae_p / tot, temp_mse=sse_t / tot, press_mse=sse_p / tot)
    degenerate = {f'const_t_frac_dev{d}': const_t[d] / max(1, n_dev[d]) for d in (1, 2)}
    degenerate.update({f'const_p_frac_dev{d}': const_p[d] / max(1, n_dev[d]) for d in (1, 2)})
    return X, np.array(labels), np.array(groups), utility, degenerate


def evaluate_both(args):
    """Same cell with the sweep pipeline (leak present) and with the fix."""
    R.build_features = _build_published
    pub = R.evaluate_cell(args)
    R.build_features = build_features_fixed
    fix = R.evaluate_cell(args)
    out = dict(sensor=pub['sensor'], temp_step=pub['temp_step'], press_step=pub['press_step'], defense_type=pub['defense_type'])
    for k in ('acc_control', 'acc_seed_mean', 'acc_seed_std', 'eff_seed_mean', 'acc_lso_mean', 'acc_lso_std', 'eff_lso_mean',
              'rec0_seed_mean', 'rec1_seed_mean', 'const_t_frac_dev1', 'const_t_frac_dev2', 'temp_mae', 'press_mae'):
        out[f'{k}_published'] = pub.get(k); out[f'{k}_fixed'] = fix.get(k)
    out['acc_published_csv'] = pub['acc_published']; out['control_matches_published'] = pub['control_matches_published']
    out['seed_accs_fixed'] = fix['seed_accs']; out['lso_accs_fixed'] = fix.get('lso_accs')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('sensor', choices=list(R.PUBLISHED))
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--seeds', type=int, default=4)
    a = ap.parse_args()
    R.N_SEEDS = a.seeds
    R.load_published(a.sensor)
    dp = PUB_DP[a.sensor]
    tasks = [(dt, dp, 'wnn_hybrid') for dt in DT_GRID] + [(0.10, dp, 'standalone'), (0.25, dp, 'standalone')]
    out_path = os.path.join(OUT_DIR, f'{a.sensor}_dT_fixed.jsonl')
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path):
            try:
                r = json.loads(line); done.add((round(r['temp_step'], 4), r['defense_type']))
            except Exception:
                pass
    tasks = [t for t in tasks if (round(t[0], 4), t[2]) not in done]
    print(f"{a.sensor}: {len(tasks)} cells at Δ_P={dp}, {a.workers} workers", flush=True)
    t0 = time.time()
    ctx = mp.get_context('fork')
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=ctx) as ex, open(out_path, 'a') as fout:
        futs = [ex.submit(evaluate_both, t) for t in tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            fout.write(json.dumps(r) + '\n'); fout.flush()
            print(f"  {i}/{len(tasks)} {r['defense_type']:10s} dT={r['temp_step']:.2f}  published: seeds={r['acc_seed_mean_published']:.4f} "
                  f"lso={r['acc_lso_mean_published']:.4f} | FIXED: seeds={r['acc_seed_mean_fixed']:.4f}±{r['acc_seed_std_fixed']:.4f} "
                  f"lso={r['acc_lso_mean_fixed']:.4f}±{r['acc_lso_std_fixed']:.4f} [{time.time() - t0:.0f}s]", flush=True)
    print(f"Done → {out_path}")


if __name__ == '__main__':
    main()
