#!/usr/bin/env python3
"""
sweep_dT_fine.py: is the accuracy-vs-Δ_T curve smooth or rugged?

The sweep grids sample Δ_T at 0.10, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30 °C and find the
hybrid minimum at 0.25 on all three sensors. On MS5607 the row minima go 68 % → 80 % → 62 %
across 0.18 / 0.20 / 0.25, on BMP280 60.7 % → 58.3 % → 53.3 % → 56.4 % across
0.18 / 0.20 / 0.25 / 0.30. Twelve points between neighbouring grid values is not split noise
(SE ≈ 0.85 pp). Either the curve is genuinely rugged at fine resolution — in which case
"fix Δ_T = 0.25 °C" is a fragile prescription and the calibration protocol must sweep Δ_T —
or the coarse grid happened to straddle a smooth minimum.

This sweeps Δ_T from 0.15 to 0.35 °C in 0.01 °C steps (21 values) for the WNN+QT hybrid on
each sensor, at that sensor's sweep Δ_P and at a common Δ_P = 3.0 Pa, with the sweep
split (control) plus 4 extra seeds and leave-session-out. It reuses revalidate_sweeps_multiseed's
per-cell evaluator, so every column has the same meaning as in the big run.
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

DT_FINE = [round(0.15 + 0.01 * k, 2) for k in range(21)]
PUB_DP = {'BMP280': 3.0, 'MS5607': 4.0, 'LPS22HB': 2.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('sensor', choices=list(R.PUBLISHED))
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--seeds', type=int, default=4)
    a = ap.parse_args()
    R.N_SEEDS = a.seeds
    R.load_published(a.sensor)
    out_path = os.path.join(OUT_DIR, f'{a.sensor}_dT_fine.jsonl')
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path):
            try:
                r = json.loads(line); done.add((round(r['temp_step'], 4), round(r['press_step'], 4)))
            except Exception:
                pass
    dps = sorted({PUB_DP[a.sensor], 3.0})
    tasks = [(dt, dp, 'wnn_hybrid') for dp in dps for dt in DT_FINE if (round(dt, 4), round(dp, 4)) not in done]
    print(f"{a.sensor}: {len(tasks)} fine-Δ_T cells (Δ_P ∈ {dps}), {a.workers} workers", flush=True)
    t0 = time.time()
    ctx = mp.get_context('fork')
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=ctx) as ex, open(out_path, 'a') as fout:
        futs = [ex.submit(R.evaluate_cell, t) for t in tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            fout.write(json.dumps(r) + '\n'); fout.flush()
            print(f"  {i}/{len(tasks)} dT={r['temp_step']:.2f} dP={r['press_step']} ctrl={r['acc_control']:.4f} "
                  f"seeds={r['acc_seed_mean']:.4f}±{r['acc_seed_std']:.4f} lso={r.get('acc_lso_mean', float('nan')):.4f} "
                  f"flatT=({r['const_t_frac_dev1']:.2f},{r['const_t_frac_dev2']:.2f}) [{time.time() - t0:.0f}s]", flush=True)
    print(f"Done → {out_path}")


if __name__ == '__main__':
    main()
