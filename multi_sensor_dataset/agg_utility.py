#!/usr/bin/env python3
"""
agg_utility.py: utility for a reader who averages, the error of block means, pressure dataset

The hybrid (WNN+QT) is compared with Gaussian noise "of equal utility", where utility is the mean absolute
error of ONE sample against the undefended stream. A legitimate reader who averages samples (a one-minute mean, an
hourly mean) is not served by that number: zero-mean noise averages out for him as it does for the adversary,
while the error of a quantized, smoothed stream is correlated from sample to sample. This script measures it.

For each recording chunk of the pressure dataset (the chunks of the sweep module, loaded by
`pressure_dataset/revalidation/audit_dp_reversal.py`, whose `apply_defense` and `DEFENSES` are used unchanged) and each defence,
the defended and the undefended stream are cut into non-overlapping blocks of L samples, each block is replaced
by its mean, and the mean absolute difference of the two block means is taken over all blocks of all chunks:

    MAE_L = mean over blocks | mean_L(defended) − mean_L(undefended) |          (L = 1 is the thesis's MAE)

per channel (temperature, pressure). The noise defences are drawn with SEEDS seeds and their MAE_L averaged; the
hybrid is deterministic. A block never crosses a chunk boundary; a chunk shorter than L gives no block.

Defences: `hybrid_0.25_3.0` (the reference configuration; its pressure step is the sensor's), `gauss_utilmatched`
(the Gaussian scaled to the hybrid's one-sample MAE) and `gauss_eps0.2`.

Usage:  python agg_utility.py --sensor BMP280|MS5607|LPS22HB
Output: agg_utility/agg_utility_<SENSOR>.csv  (sensor, defense, block, seconds, n_blocks, mae_T, mae_P, n_seeds)
"""
import argparse
import csv
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
AUDIT = os.path.join(HERE, '..', 'pressure_dataset', 'revalidation', 'audit_dp_reversal.py')
OUT = os.path.join(HERE, 'agg_utility')
SENSORS = ['BMP280', 'MS5607', 'LPS22HB']
DEFENCES = ['hybrid_0.25_3.0', 'gauss_utilmatched', 'gauss_eps0.2']
BLOCKS = [1, 4, 16, 64, 256, 1024, 4096]     # samples; at the nominal 5 Hz: 0.2 s … 13.7 min (256 is one window)
SEEDS = [0, 1, 2]
FS = 5.0                                     # the pressure dataset's nominal rate, as in every script on it
COLUMNS = ['sensor', 'defense', 'block', 'seconds', 'n_blocks', 'mae_T', 'mae_P', 'n_seeds']


def load(sensor, path=AUDIT):
    """The audit module with its sweep module loaded for one sensor (it reads `--sensor` at import)."""
    argv = sys.argv
    sys.argv = [path, '--sensor', sensor]
    try:
        spec = importlib.util.spec_from_file_location(f'audit_dp_reversal_{sensor}', path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.argv = argv
    return mod


def block_abs_error(raw, dfd, L):
    """(sum of |block mean of dfd − block mean of raw|, number of blocks) over non-overlapping blocks of L."""
    n = len(raw) // L
    if n < 1:
        return 0.0, 0
    r = np.asarray(raw[:n * L], float).reshape(n, L).mean(axis=1)
    d = np.asarray(dfd[:n * L], float).reshape(n, L).mean(axis=1)
    return float(np.abs(d - r).sum()), n


def one_pass(chunks, apply_defense, cfg, seed, blocks=BLOCKS):
    """{L: (MAE_T, MAE_P, n_blocks)} of one defence with one noise seed, over all chunks."""
    rng = np.random.RandomState(seed)
    acc = {L: [0.0, 0.0, 0] for L in blocks}
    for ch in chunks:
        t_raw, p_raw = np.asarray(ch['temperature_C'], float), np.asarray(ch['pressure_Pa'], float)
        t, p = apply_defense(t_raw, p_raw, cfg, rng)
        for L in blocks:
            st, n = block_abs_error(t_raw, t, L)
            sp, _ = block_abs_error(p_raw, p, L)
            acc[L][0] += st
            acc[L][1] += sp
            acc[L][2] += n
    return {L: (a[0] / a[2], a[1] / a[2], a[2]) for L, a in acc.items() if a[2]}


def rows_for(sensor, chunks, apply_defense, defenses, names=DEFENCES, blocks=BLOCKS, seeds=SEEDS, fs=FS):
    """One row per defence and block length: the MAE of block means, averaged over the seeds of a noise defence."""
    out = []
    for name in names:
        cfg = defenses[name]
        use = seeds if cfg['kind'] != 'hybrid' else seeds[:1]          # the hybrid draws nothing
        passes = [one_pass(chunks, apply_defense, cfg, s, blocks) for s in use]
        for L in blocks:
            if L not in passes[0]:
                continue
            out.append(dict(sensor=sensor, defense=name, block=L, seconds=L / fs, n_blocks=passes[0][L][2],
                            mae_T=float(np.mean([q[L][0] for q in passes])),
                            mae_P=float(np.mean([q[L][1] for q in passes])), n_seeds=len(use)))
    return out


def write(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, COLUMNS, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    return path


def main(argv=None, loader=load, out_root=OUT):
    ap = argparse.ArgumentParser()
    ap.add_argument('--sensor', choices=SENSORS, required=True)
    a = ap.parse_args(argv)
    AD = loader(a.sensor)
    rows = rows_for(a.sensor, AD.P.RAW_CHUNKS, AD.apply_defense, AD.DEFENSES)
    print(write(rows, os.path.join(out_root, f'agg_utility_{a.sensor}.csv')))
    return 0


if __name__ == '__main__':  # pragma: no cover
    sys.exit(main())
