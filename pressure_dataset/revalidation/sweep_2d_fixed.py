#!/usr/bin/env python3
"""
sweep_2d_fixed.py: a reduced (Δ_T, Δ_P) grid with the flat-window leak closed

sweep_dT_fixed.py sweeps Δ_T at each sensor's sweep Δ_P, a 1-D slice whose Δ_P coordinate
came from the leaky grid. This runs a reduced joint grid with the fixed feature extraction
(flat quantized windows zeroed before demeaning) so that a
joint interior optimum, if any, can show itself, and extends Δ_T to 0.60 °C on MS5607, whose
fixed curve was still falling at 0.35 °C.

Grid: hybrid, Δ_T ∈ {0.10, 0.15, 0.20, 0.25, 0.30, 0.35} (+ 0.40, 0.50, 0.60 on MS5607) ×
Δ_P ∈ {1.0, 2.0, 3.0, 4.0, 6.0, 9.0, 15.0}; 4 seeds + leave-session-out per cell.
Note that every Δ_P here is dyadic, so the pressure channel never had the leak.
"""
import os
import sys
import json
import time
import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, OUT_DIR)
import revalidate_sweeps_multiseed as R
import sweep_dT_fixed as F

DT = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35]
DP = [1.0, 2.0, 3.0, 4.0, 6.0, 9.0, 15.0]


def evaluate_fixed(args):
    R.build_features = F.build_features_fixed
    r = R.evaluate_cell(args)
    r['pipeline'] = 'fixed'
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('sensor', choices=list(R.PUBLISHED))
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--seeds', type=int, default=4)
    a = ap.parse_args()
    R.N_SEEDS = a.seeds
    R.load_published(a.sensor)
    dts = DT + ([0.40, 0.50, 0.60] if a.sensor == 'MS5607' else [])
    out_path = os.path.join(OUT_DIR, f'{a.sensor}_2d_fixed.jsonl')
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path):
            try:
                r = json.loads(line); done.add((round(r['temp_step'], 4), round(r['press_step'], 4)))
            except Exception:
                pass
    tasks = [(dt, dp, 'wnn_hybrid') for dt in dts for dp in DP if (round(dt, 4), round(dp, 4)) not in done]
    print(f"{a.sensor}: {len(tasks)} fixed-pipeline cells, {a.workers} workers", flush=True)
    t0 = time.time()
    ctx = mp.get_context('fork')
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=ctx) as ex, open(out_path, 'a') as fout:
        futs = [ex.submit(evaluate_fixed, t) for t in tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            fout.write(json.dumps(r) + '\n'); fout.flush()
            print(f"  {i}/{len(tasks)} dT={r['temp_step']:.2f} dP={r['press_step']:4.1f} seeds={r['acc_seed_mean']:.4f}±{r['acc_seed_std']:.4f} "
                  f"lso={r.get('acc_lso_mean', float('nan')):.4f}±{r.get('acc_lso_std', float('nan')):.4f} "
                  f"pMAE={r['press_mae']:.2f} [{time.time() - t0:.0f}s]", flush=True)
    print(f"Done → {out_path}")


if __name__ == '__main__':
    main()
