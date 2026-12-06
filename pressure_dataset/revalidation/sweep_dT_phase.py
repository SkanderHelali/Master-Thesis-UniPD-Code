#!/usr/bin/env python3
"""
sweep_dT_phase.py: is the Δ_T = 0.25 °C minimum a sensor property or a grid-phase coincidence?

The fine sweep (sweep_dT_fine.py) shows a sharp local minimum at exactly Δ_T = 0.25 °C on all
three pressure sensors, with 0.24 and 0.26 °C worse by 4–19 pp. In a stable room the temperature
of each unit sits within a few quantization bins for hours, so WHERE the bin edges fall relative
to each unit's absolute temperature (its "phase" on the grid) governs how often its windows step.
That phase depends on the room, the units' offsets and Δ_T — not on the silicon.

Test: add a constant offset to the raw temperature of BOTH units before the defence (this changes
the grid phase and nothing else — the units' relative offset, drift and noise are untouched), and
re-run Δ_T ∈ {0.24, 0.25, 0.26} at the sweep Δ_P. If the 0.25 minimum survives every offset it
is a property of the pipeline/sensor; if it moves or vanishes it was the phase.

Offsets: 0 (control, must reproduce the fine-sweep cell), +0.05, +0.10, +0.125 (half a 0.25 step).
"""
import os
import sys
import json
import time
import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, OUT_DIR)
import revalidate_sweeps_multiseed as R

DT = [0.24, 0.25, 0.26]
OFFSETS = [0.0, 0.05, 0.10, 0.125]
PUB_DP = {'BMP280': 3.0, 'MS5607': 4.0, 'LPS22HB': 2.0}
_ORIG = None


def evaluate_with_offset(args):
    offset, dt, dp = args
    # shift temperature of every chunk (both units) by the same constant, evaluate, restore
    for ch, t0 in zip(R.P.RAW_CHUNKS, _ORIG):
        ch['temperature_C'] = t0 + offset
    r = R.evaluate_cell((dt, dp, 'wnn_hybrid'))
    r['offset_C'] = offset
    return r


def main():
    global _ORIG
    ap = argparse.ArgumentParser()
    ap.add_argument('sensor', choices=list(R.PUBLISHED))
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--seeds', type=int, default=4)
    a = ap.parse_args()
    R.N_SEEDS = a.seeds
    R.load_published(a.sensor)
    _ORIG = [ch['temperature_C'].copy() for ch in R.P.RAW_CHUNKS]
    out_path = os.path.join(OUT_DIR, f'{a.sensor}_dT_phase.jsonl')
    tasks = [(o, dt, PUB_DP[a.sensor]) for o in OFFSETS for dt in DT]
    print(f"{a.sensor}: {len(tasks)} cells (offsets {OFFSETS} × Δ_T {DT} at Δ_P={PUB_DP[a.sensor]})", flush=True)
    t0 = time.time()
    ctx = mp.get_context('fork')
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=ctx) as ex, open(out_path, 'w') as fout:
        futs = [ex.submit(evaluate_with_offset, t) for t in tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            fout.write(json.dumps(r) + '\n'); fout.flush()
            print(f"  {i}/{len(tasks)} offset=+{r['offset_C']:.3f} dT={r['temp_step']:.2f} ctrl={r['acc_control']:.4f} "
                  f"seeds={r['acc_seed_mean']:.4f}±{r['acc_seed_std']:.4f} lso={r.get('acc_lso_mean', float('nan')):.4f} "
                  f"flatT=({r['const_t_frac_dev1']:.2f},{r['const_t_frac_dev2']:.2f}) [{time.time() - t0:.0f}s]", flush=True)
    print(f"Done → {out_path}")


if __name__ == '__main__':
    main()
