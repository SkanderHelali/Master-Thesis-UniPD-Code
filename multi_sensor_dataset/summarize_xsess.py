#!/usr/bin/env python3
"""
summarize_xsess.py — tables from xsess/prelim_<MODEL>.jsonl (cross_session.py) next to the
within-s01 numbers (prelim_<MODEL>.jsonl) → xsess_summary.md.

A cross-session cell is one fold: "s01→s02" trains on s01 and tests on s02. It shows the effective
accuracy max(acc, 1 − acc), with the raw accuracy beside it whenever the raw one is below 50 % (the
classifier is consistently wrong: the separating feature reversed between the sessions), and * when
the classifier collapsed onto one class (a per-class recall < 0.05). The within-s01 cell is the
mean over the four held-out blocks (min–max), same config, calibration and featset.
"""
import os
import sys
import json

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from summarize_prelim import eff_cell  # noqa: E402

XDIR = os.path.join(HERE, 'xsess')
PRESSURE = ['BMP280', 'MS5607', 'LPS22HB']
MODELS = PRESSURE + ['LIS3DH', 'ADXL343', 'MSA311', 'MLX90393', 'TMAG5273', 'LIS3MDL', 'VEML7700', 'TSL2591',
                     'LTR390', 'VL53L0X', 'APDS9960', 'VCNL4040', 'SGP40', 'AGS02MA', 'ENS160']
P_CFGS = ['clean', 'qt_0.35', 'hyb_0.10', 'hyb_0.25', 'hyb_0.35', 'hyb_0.50', 'hyb_1.00']
G_CFGS = ['clean', 'wnn', 'qt_k4', 'hyb_k1', 'hyb_k4', 'hyb_k16', 'hyb_k64']
DEFENDED = {m: 'hyb_0.35' for m in PRESSURE}


def x_cell(g):
    """One fold's cell: 'eff' or 'eff (raw r)', * if collapsed; '' when absent."""
    if g.empty:
        return ''
    r = g.iloc[0]
    if r.get('skipped') is True or pd.isna(r.get('acc')):
        return 'skip'
    eff = max(r.acc, 1 - r.acc)
    s = f'{100 * eff:.1f}' + (f' (raw {100 * r.acc:.1f})' if r.acc < 0.5 else '')
    # collapse is judged on the adversary that inverts a consistently wrong classifier
    recs = (r.rec0, r.rec1) if r.acc >= 0.5 else (1 - r.rec0, 1 - r.rec1)
    return s + ('*' if min(recs) < 0.05 else '')


def load(model):
    xp = os.path.join(XDIR, f'prelim_{model}.jsonl')
    if not os.path.exists(xp):
        return None, None, None
    x = pd.read_json(xp, lines=True)
    meta = json.load(open(os.path.join(XDIR, f'prelim_{model}_meta.json')))
    wp = os.path.join(HERE, f'prelim_{model}.jsonl')
    w = pd.read_json(wp, lines=True) if os.path.exists(wp) else pd.DataFrame()
    for d in (x, w):
        if 'skipped' in d:
            d.drop(d.index[d.skipped.eq(True)], inplace=True)
    return x, w, meta


def pick(d, attack, cfg, calib, fs, fold=None, M=1):
    if d.empty:
        return d
    g = d[(d.attack == attack) & (d.config == cfg) & (d.calib == calib) & (d.featset == fs) & (d.M == M)]
    return g if fold is None else g[g.fold == fold]


def directions(meta):
    s = meta['sessions']
    return [(f'{a}→{b}', b) for a in s for b in s if a != b] if len(s) == 2 else [(f'→{b}', b) for b in s]


def headline(models):
    L = ['## Headline: within-s01 against across sessions\n',
         'Per-window adversary, featset both (shape + level), calibration from the training data (blocks of s01 '
         'within; the other session across). Defended config: WNN+QT at ΔT 0.35 °C (pressure) or k = 16 σ (the '
         'rest). Persistent observer: features averaged over M = 16 windows, same calibration.\n',
         '| model | clean within s01 | clean s01→s02 | clean s02→s01 | defended within | defended s01→s02 | '
         'defended s02→s01 | M=16 within | M=16 s01→s02 | M=16 s02→s01 |',
         '|---|---|---|---|---|---|---|---|---|---|']
    for m in models:
        x, w, meta = load(m)
        if x is None:
            L.append(f'| {m} | not run |' + ' |' * 8)
            continue
        dfd = DEFENDED.get(m, 'hyb_k16')
        cells = []
        for cfg, attack, M in (('clean', 'per_window', 1), (dfd, 'per_window', 1), (dfd, 'persist', 16)):
            cells.append(eff_cell(pick(w, attack, cfg, 'train', 'both', M=M)) if not w.empty else '')
            cells += [x_cell(pick(x, attack, cfg, 'train', 'both', fold, M)) for _, fold in directions(meta)]
        L.append(f'| {m} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(L) + '\n'


def section(model):
    x, w, meta = load(model)
    if x is None:
        return f'## {model}\n\nnot run\n'
    rails = meta.get('rails') or ['temperature_C', 'pressure_Pa']
    cfg_order = P_CFGS if model in PRESSURE else G_CFGS
    cfgs = [c for c in cfg_order if c in set(x.config)]
    dirs = directions(meta)
    calibs = [c for c in ('none', 'calibseg', 'train') if c in set(x.calib)]
    L = [f'## {model}' + (' (chip-paced: index domain)' if meta.get('paced') == 'chip' else '') + '\n']
    notes = meta['session_notes']
    L.append('Data: ' + '; '.join(
        f"{s} {n['inventory']['1']['samples']:,} / {n['inventory']['2']['samples']:,} samples, "
        f"{n['inventory']['1']['span_h']:.1f} h" for s, n in notes.items()) + '.\n')
    off = meta['offsets_u1_minus_u2']
    L.append('| channel | ' + ' | '.join(f'offset u1 − u2 {k}' for k in off) + ' |')
    L.append('|---|' + '---|' * len(off))
    for r in rails:
        L.append(f'| {r} | ' + ' | '.join(f'{off[k][r]:+.4g}' for k in off) + ' |')
    L.append('')
    L.append('### Per-window adversary, effective % (calibration = training data)\n')
    L.append('| config | within s01 both | ' + ' | '.join(f'{d} {fs}' for d, _ in dirs for fs in ('shape', 'level', 'both'))
             + ' |')
    L.append('|---|---|' + '---|' * (3 * len(dirs)))
    for cfg in cfgs:
        L.append(f'| {cfg} | {eff_cell(pick(w, "per_window", cfg, "train", "both"))} | ' +
                 ' | '.join(x_cell(pick(x, 'per_window', cfg, 'train', fs, fold)) for _, fold in dirs
                            for fs in ('shape', 'level', 'both')) + ' |')
    L.append('')
    other = [c for c in calibs if c != 'train']
    if other:
        L.append('### Per-window adversary, featset both, other calibrations (effective %)\n')
        L.append('| config | ' + ' | '.join(f'{c} within s01 | ' + ' | '.join(f'{c} {d}' for d, _ in dirs)
                                             for c in other) + ' |')
        L.append('|---|' + '---|' * (len(other) * (1 + len(dirs))))
        for cfg in cfgs:
            L.append(f'| {cfg} | ' + ' | '.join(
                eff_cell(pick(w, 'per_window', cfg, c, 'both')) + ' | ' +
                ' | '.join(x_cell(pick(x, 'per_window', cfg, c, 'both', fold)) for _, fold in dirs) for c in other) + ' |')
        L.append('')
    Ms = sorted(set(x[x.attack == 'persist'].M))
    L.append('### Persistent observer, featset both, calibration = training data (effective %)\n')
    L.append('| config | ' + ' | '.join(f'M={M} within | ' + ' | '.join(f'M={M} {d}' for d, _ in dirs) for M in Ms) + ' |')
    L.append('|---|' + '---|' * (len(Ms) * (1 + len(dirs))))
    for cfg in cfgs:
        L.append(f'| {cfg} | ' + ' | '.join(
            eff_cell(pick(w, 'persist', cfg, 'train', 'both', M=M)) + ' | ' +
            ' | '.join(x_cell(pick(x, 'persist', cfg, 'train', 'both', fold, M)) for _, fold in dirs) for M in Ms) + ' |')
    L.append('')
    pl = x[x.attack == 'paired_level']
    cols = [c for c in pl.columns if c.endswith('_paired_eff') and pl[c].notna().any()]
    if cols:
        L.append('### Aligned-stream adversary ("which unit reads higher", effective %) per channel\n')
        L.append('| config | calibration | ' + ' | '.join(f'{c[:-len("_paired_eff")]} {d}' for c in cols for d, _ in dirs) + ' |')
        L.append('|---|---|' + '---|' * (len(cols) * len(dirs)))
        for cfg in cfgs:
            for c in calibs:
                g = pl[(pl.config == cfg) & (pl.calib == c)]
                L.append(f'| {cfg} | {c} | ' + ' | '.join(
                    (f"{100 * g[g.fold == fold][col].iloc[0]:.1f}" if len(g[g.fold == fold]) else '')
                    for col in cols for _, fold in dirs) + ' |')
        L.append('')
    return '\n'.join(L)


def main():
    models = [a for a in sys.argv[1:] if not a.startswith('--')] or MODELS
    metas = [load(m)[2] for m in models]
    meta = next((m for m in metas if m), None)
    windows = '; '.join(f"{s}: {n['window']}" for s, n in meta['session_notes'].items()) if meta else 'no output yet'
    out = ['# Cross-session evaluation: s01 ↔ s02\n',
           f'Sessions and analysed windows: {windows}.\n',
           'Split = leave-one-SESSION-out: s01→s02 trains on s01 and tests on s02, and the reverse. The pipelines '
           'are those of the within-s01 evaluation, unchanged (`prelim_pressure.py`, `prelim_generic.py`) with chunks labelled by '
           'session (`cross_session.py`); a self-check re-ran the within-s01 block-out path and matched its stored '
           'rows. Calibration `train` takes the offsets from the training session; `calibseg` from '
           'calib_20261019b (before s01). Pooled over both sessions, as the within-s01 evaluation pooled over blocks: the noise floor '
           'σ (the QT step unit), the value lattice and the chip-paced window length.\n',
           'Limits: two sessions only, one RF seed, and no swap in these data, so every separation '
           'reads "unit or slot". Cross-session numbers include whatever changed between the sessions '
           '(ambient, the divider beside the Pi from s02).\n',
           'What these numbers show and what they do not: between s01 and s02 nothing physical moved (same slots, '
           'target and bench; the divider from s02 on), so a slot microclimate would carry over to the other session '
           'as well as a chip property. A cross-session number close to the within-s01 one says that the within-s01 '
           'results are not an artefact of one session; it does not say that the fingerprint belongs to the device. '
           'The swapped session s03 separates the two.\n',
           'Chip-paced window lengths here (pooled rate over both sessions) differ from the within-s01 ones (s01 only) '
           'by 0–4 samples in about 5,000 (ADXL343 +4, MSA311 −1, LIS3MDL +1, LTR390 −1, LIS3DH and ENS160 0), so '
           'the within and across columns are the same cells.\n',
           'VL53L0X: read its raw accuracies, not the effective ones. Its classifiers are consistently WRONG across '
           'sessions (raw 1–24 %) because the inter-unit range offset reversed: −2.74 mm in s01, +2.76 mm in s02. In '
           '3-h means (computed separately, not by this script) it follows the bench temperature (r = −0.73 against BMP280-1), the two units in opposite '
           'directions (r = −0.57 / +0.66), and unit 2 falls steadily from 97 to 91 mm over the five days; no step '
           'at the divider. So the pair\'s level is not a stable fingerprint across days. Chip temperature drift or a '
           'slowly tilting target: open; a monotone 6 mm creep looks more like geometry.\n',
           'The persistent observer (feature averaging over M windows) scores below the per-window adversary for '
           'some models (VEML7700, LTR390, LIS3MDL, ADXL343). The same holds within s01, so it is not specific '
           'to this split; the cause was not examined.\n',
           headline(models)]
    out += [section(m) for m in models]
    path = os.path.join(HERE, 'xsess_summary.md')
    open(path, 'w').write('\n'.join(out))
    print(path)


if __name__ == '__main__':
    main()
