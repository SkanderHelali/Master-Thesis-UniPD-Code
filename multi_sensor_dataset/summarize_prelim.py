#!/usr/bin/env python3
"""
summarize_prelim.py: tables from prelim_<SENSOR>.jsonl / _meta.json → prelim_pressure_summary.md
Every number names its split (leave-one-block-out inside s01), its M
and its featset; accuracies are effective, max(a, 1 − a), with the per-block list beside the mean.
"""
import os
import sys
import json

import numpy as np
import pandas as pd

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(OUT_DIR), 'pressure_dataset', 'revalidation'))
import apx_pipeline as A  # noqa: E402

SENSORS = ['BMP280', 'MS5607', 'LPS22HB']
# pressure dataset, unit 1 − unit 2, mean over its sessions (raw_off_* in the revalidation's <S>_calibrated.jsonl)
FIRST = {'BMP280': (-0.49, -63.9), 'MS5607': (2.72, -44.6), 'LPS22HB': (1.20, 2.8)}
CFG_ORDER = ['clean', 'qt_0.25', 'qt_0.35'] + [f'hyb_{x:.2f}' for x in (0.10, 0.20, 0.24, 0.25, 0.26, 0.35, 0.50, 1.00)] \
    + ['hyb_0.35_dp0.5x', 'hyb_0.35_dp2x', 'hyb_0.35_dp4x']


def eff_cell(g):
    """'mean eff (min–max over blocks) [pooled acc ± CI]'; a collapsed fold (a recall < 0.05) is marked *."""
    if g.empty:
        return ''
    s = A.summarize_folds(g.to_dict('records'))
    effs = [A.effective(a) for a in g.acc]
    collapsed = ((g.rec0 < 0.05) | (g.rec1 < 0.05)).any()
    return (f"{100 * s['eff_mean']:.1f} ({100 * min(effs):.0f}–{100 * max(effs):.0f})"
            f"{'*' if collapsed else ''}")


def sensor_section(sensor, quick=False):
    sfx = '_quick' if quick else ''
    path = os.path.join(OUT_DIR, f'prelim_{sensor}{sfx}.jsonl')
    if not os.path.exists(path):
        return f'## {sensor}\n\nnot run\n'
    d = pd.read_json(path, lines=True)
    m = json.load(open(os.path.join(OUT_DIR, f'prelim_{sensor}{sfx}_meta.json')))
    cfgs = [c for c in CFG_ORDER if c in set(d.config)]
    L = [f'## {sensor}\n']
    inv = m['inventory']
    L.append(f"Data: s01, {inv['1']['samples']:,} / {inv['2']['samples']:,} samples (unit 1 / 2), "
             f"{inv['1']['span_h']:.1f} h span, {inv['1']['rate_hz']:.3f} Hz, gaps over 3× the step: "
             f"{inv['1']['gaps']} / {inv['2']['gaps']} (longest {inv['1']['longest_step_s']:.0f} s); partial samples dropped "
             f"{m['dropped_partial']['1']} / {m['dropped_partial']['2']}. Blocks: "
             + ', '.join(f"{b['name']} {b['hours']:.1f} h" for b in m['blocks'])
             + f", guard {m['guard_ms'] / 60000:.0f} min each side. Calibration segment {CALIB_NAME}: "
             f"{m['calib_inventory']['1']['samples']:,} samples, first {m['calib_skip_ms'] / 60000:.0f} min dropped.\n")
    nf = m['noise_floor']
    L.append(f"Noise floor (σ of first differences / √2; robust MAD version in brackets): pressure "
             f"{nf['pressure_Pa']['1']['std']:.3f} [{nf['pressure_Pa']['1']['robust']:.3f}] / "
             f"{nf['pressure_Pa']['2']['std']:.3f} [{nf['pressure_Pa']['2']['robust']:.3f}] Pa, temperature "
             f"{nf['temperature_C']['1']['std']:.4f} / {nf['temperature_C']['2']['std']:.4f} °C. "
             f"Δ_P used = {m['press_step']} Pa (the sweeps' step was {m['published_press_step']} Pa).\n")
    off = m['offsets_u1_minus_u2']
    L.append('| raw offset, unit 1 − unit 2 | ' + ' | '.join(off) + ' | pressure dataset |')
    L.append('|---|' + '---|' * (len(off) + 1))
    L.append('| temperature (°C) | ' + ' | '.join(f"{v['temperature_C']:+.3f}" for v in off.values())
             + f' | {FIRST[sensor][0]:+.2f} |')
    L.append('| pressure (Pa) | ' + ' | '.join(f"{v['pressure_Pa']:+.2f}" for v in off.values())
             + f' | {FIRST[sensor][1]:+.1f} |\n')

    pw = d[d.attack == 'per_window']
    L.append('### Per-window adversary, effective accuracy % — mean over held-out blocks (min–max); * = a block '
             'where the classifier collapsed onto one class (recall < 0.05)\n')
    calibs = [c for c in ['none', 'calibseg', 'train'] if c in set(d.calib)]
    head = '| config | ' + ' | '.join(f'{c} {fs}' for c in calibs for fs in ('shape', 'level', 'both')) + ' |'
    L += [head, '|---|' + '---|' * (3 * len(calibs))]
    for cfg in cfgs:
        L.append(f'| {cfg} | ' + ' | '.join(eff_cell(pw[(pw.config == cfg) & (pw.calib == c) & (pw.featset == fs)])
                                            for c in calibs for fs in ('shape', 'level', 'both')) + ' |')
    L.append('')

    ps = d[(d.attack == 'persist') & d.get('skipped', pd.Series(False, index=d.index)).ne(True)]
    Ms = sorted(set(ps.M))
    L.append('### Persistent observer (feature average over M random windows of one chunk), effective accuracy %, '
             'calibration = train blocks\n')
    head = '| config | ' + ' | '.join(f'{fs} M={M}' for fs in ('shape', 'both') for M in Ms) + ' |'
    L += [head, '|---|' + '---|' * (2 * len(Ms))]
    for cfg in cfgs:
        L.append(f'| {cfg} | ' + ' | '.join(eff_cell(ps[(ps.config == cfg) & (ps.calib == 'train') & (ps.featset == fs)
                                                        & (ps.M == M)]) for fs in ('shape', 'both') for M in Ms) + ' |')
    L.append('')

    pl = d[d.attack == 'paired_level']
    L.append('### Aligned-stream adversary ("who reads higher", sign known), held-out block: effective % '
             '(fraction of tied window means %)\n')
    head = '| config | ' + ' | '.join(f'{c} T | {c} P' for c in calibs) + ' |'
    L += [head, '|---|' + '---|' * (2 * len(calibs))]
    for cfg in cfgs:
        cells = []
        for c in calibs:
            g = pl[(pl.config == cfg) & (pl.calib == c)]
            for ch in ('T', 'P'):
                cells.append(f"{100 * g[f'{ch}_paired_eff'].mean():.1f} ({100 * g[f'{ch}_frac_equal'].mean():.0f})"
                             if len(g) else '')
        L.append(f'| {cfg} | ' + ' | '.join(cells) + ' |')
    L.append('')

    L.append('### Utility and flat windows (calibration = train blocks, whole stream)\n')
    L += ['| config | MAE T (°C) | MAE P (Pa) | flat T u1 / u2 % | flat P u1 / u2 % |', '|---|---|---|---|---|']
    u = d[d.calib == 'train'].groupby('config')[['temp_mae', 'press_mae', 'flat_T_u1', 'flat_T_u2', 'flat_P_u1',
                                                 'flat_P_u2']].mean()
    for cfg in cfgs:
        r = u.loc[cfg]
        L.append(f"| {cfg} | {r.temp_mae:.4f} | {r.press_mae:.3f} | {100 * r.flat_T_u1:.1f} / {100 * r.flat_T_u2:.1f} | "
                 f"{100 * r.flat_P_u1:.1f} / {100 * r.flat_P_u2:.1f} |")
    L.append('')
    ctrl = pw[(pw.config == 'clean') & (pw.calib == 'none') & (pw.featset == 'shape')].sort_values('fold')
    L.append('Control numbers stored with this session (clean, no calibration, shape features, per block): '
             + ', '.join(f'{r.fold} {r.acc:.4f}' for r in ctrl.itertuples()) + '\n')
    return '\n'.join(L)


CALIB_NAME = 'calib_20261019b'


def main():
    quick = '--quick' in sys.argv
    sensors = [a for a in sys.argv[1:] if not a.startswith('--')] or SENSORS
    out = ['# Preliminary filtering check: the three pressure pairs of s01\n',
           'Limits: one session, no position swap in these data, one RF seed. Split = leave-one-block-out inside s01 '
           '(chronological blocks with a guard band), not leave-session-out. Every separation below reads '
           '"unit or slot": only the swap separates the two. Generated by `summarize_prelim.py` from `prelim_<SENSOR>.jsonl`.\n',
           'Two caveats. (1) The calibration constants here are not rounded to the channels\' resolution (temperature '
           'on a 0.01 °C lattice), so the unquantised calibrated cells (`clean` × calibseg / train) could carry the '
           'fractional-part leak found in `prelim_generic.py` (a non-integer offset gives each unit its own fractional '
           'part); their level cells read 52–54 %, no sign of it, and every quantised cell is immune (QT puts both '
           'units on one lattice). (2) The pressure-dataset MS5607 offsets come from its own logger, which applied '
           'MS5611 coefficients: its pressure column is not comparable.\n']
    out += [sensor_section(s, quick) for s in sensors]
    path = os.path.join(OUT_DIR, f'prelim_pressure_summary{"_quick" if quick else ""}.md')
    open(path, 'w').write('\n'.join(out))
    print(path)


if __name__ == '__main__':
    main()
