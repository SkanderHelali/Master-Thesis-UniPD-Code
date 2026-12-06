#!/usr/bin/env python3
"""
sweep_full_fixed.py: the complete 448-cell grid with the flat-window leak closed

sweep_dT_fixed.py (one Δ_T slice per sensor) and sweep_2d_fixed.py (a reduced joint grid) show
that with the flat-window guard there is no interior optimum. This runs the ENTIRE sweep
grid (14 Δ_T × 16 Δ_P × {standalone, WNN+QT} = 448 cells per sensor) with the guarded pipeline,
so that heatmaps and privacy–utility frontiers can be drawn from leak-free numbers,
and the size of the leak is known for every cell.

Per cell: the fixed pipeline only (sweep split, 4 further seeds, leave-one-session-out). The
unguarded pipeline for every cell comes with 8 seeds + LSO from <sensor>_multiseed.jsonl
(revalidate_sweeps_multiseed.py), so the leak per cell is computed from that file.
In-script control: at the dyadic Δ_T = 0.25 °C row the flat guard is a no-op,
so the fixed pipeline's sweep-split accuracy must reproduce the sweep CSV to the last digit
(32 cells per sensor); everywhere else `control_matches_published` is expected to be False.

Usage:  python sweep_full_fixed.py BMP280 [--workers 8] [--seeds 4]
Output: <sensor>_full_fixed.jsonl (resumable)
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


def evaluate_fixed(args):
    R.build_features = F.build_features_fixed
    r = R.evaluate_cell(args)
    r['pipeline'] = 'fixed'
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('sensor', choices=list(R.PUBLISHED))
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--seeds', type=int, default=4)
    a = ap.parse_args()
    R.N_SEEDS = a.seeds
    R.load_published(a.sensor)
    out_path = os.path.join(OUT_DIR, f'{a.sensor}_full_fixed.jsonl')
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path):
            try:
                r = json.loads(line)
                done.add((round(r['temp_step'], 4), round(r['press_step'], 4), r['defense_type']))
            except Exception:
                pass
    tasks = [(dt, dp, d) for dt in R.TEMP_STEPS for dp in R.PRESS_STEPS for d in ('wnn_hybrid', 'standalone')
             if (round(dt, 4), round(dp, 4), d) not in done]
    print(f"{a.sensor}: {len(tasks)} cells ({len(done)} done), fixed pipeline, {a.seeds} seeds + LSO, {a.workers} workers", flush=True)
    t0 = time.time(); n_ok = 0; n_dy = 0
    ctx = mp.get_context('fork')
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=ctx) as ex, open(out_path, 'a') as fout:
        futs = [ex.submit(evaluate_fixed, t) for t in tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            fout.write(json.dumps(r) + '\n'); fout.flush()
            dyadic = abs(r['temp_step'] - 0.25) < 1e-9
            n_dy += dyadic; n_ok += dyadic and bool(r['control_matches_published'])
            if i % 8 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)} {r['defense_type']:10s} dT={r['temp_step']:.2f} dP={r['press_step']:4.1f} "
                      f"pubCSV={r['acc_published']:.4f} fixed={r['acc_seed_mean']:.4f} "
                      f"lso_fixed={r.get('acc_lso_mean', float('nan')):.4f} [0.25-row control {n_ok}/{n_dy}] [{time.time() - t0:.0f}s]", flush=True)
    print(f"Done {a.sensor} → {out_path}  ({time.time() - t0:.0f}s, 0.25-row control reproduced {n_ok}/{n_dy})", flush=True)


if __name__ == '__main__':
    main()
