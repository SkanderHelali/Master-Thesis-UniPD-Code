#!/usr/bin/env python3
"""
summarize_swap.py: swap/ (swap_eval.py, swap_rate.py) next to xsess/ (s01 ↔ s02) → swap_summary.md

A swap cell is one fold of swap/primary (train s01 + s02, test s03_swapped) or swap/reverse (train s03,
test s01 + s02). It is read in RAW accuracy against the unit labels, with both per-class recalls; the
effective accuracy max(acc, 1 − acc) is shown only where the question is whether a defence holds.

The verdict rule, fixed before any s03 result was read (`verdict`):
  * baseline = the same cell across s01 ↔ s02 (xsess, no swap), raw accuracy in both directions. Below
    70 % in either direction there is no fingerprint that carried over without a swap, so there is nothing
    to follow: 'unstable before the swap' if a direction was at or below 30 % (consistently wrong across
    days, as VL53L0X's level), otherwise 'weak before the swap';
  * a cell whose classifier collapsed (the lowest per-class recall of the adversary that inverts a
    consistently wrong classifier, below 0.05) gets 'collapsed';
  * otherwise raw ≥ 85 'device', 70–85 'device (partial)', 30–70 'neither', 15–30 'slot (partial)', ≤ 15 'slot'.
Components: SHAPE = clean, featset shape (demeaned windows: blind to an offset, so any calibration gives
the same test; calibration `train` is the one shown); LEVEL = clean, featset level, calibration `none`
(each unit's offset kept in training and test); ALIGNED = the time-aligned "which unit reads higher" per
channel (clean, uncalibrated; no classifier): the share of non-tied window pairs on the side unit 1 held
before the swap, scored by the same rule with s01 and s02 as the baseline.

Next to the rule, not part of it: the transfer index (raw − 50) / (baseline − 50), baseline = the mean of the
two s01 ↔ s02 raw accuracies of the same cell: +1 = everything that carried over between s01 and s02 follows
the device, −1 = it all follows the slot, 0 = neither. It covers baselines the absolute thresholds cannot credit (the unswapped BMP280,
72 %); shown only where the baseline is at least 55 %.

The level decomposition (`decompose`): with the offset u1 − u2 = d_dev + d_slot before the swap (unit 1 in
slot A) and d_dev − d_slot after it (unit 1 in slot B), d_dev = (pre + post) / 2 and d_slot = (pre − post) / 2,
pre = mean of the s01 and s02 offsets, post = the s03 offset; the same from the two calibration segments
(19 Oct before, 24 Oct after). The s01 − s02 difference is the drift scale it has to beat. For the pressure
pairs (not swapped) the same arithmetic has no meaning: d_slot there is drift between the sessions.

Usage:  python summarize_swap.py
Output: swap_summary.md
"""
import os
import sys
import json

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from summarize_xsess import MODELS, PRESSURE, P_CFGS, G_CFGS  # noqa: E402

SWAP = os.path.join(HERE, 'swap')
XDIR = os.path.join(HERE, 'xsess')
S03 = 's03_swapped'
FIXED = {m: 'hyb_0.35' for m in PRESSURE}
G_FIXED = 'hyb_k16'
DEVICE, DEVICE_PART, SLOT_PART, SLOT = 85.0, 70.0, 30.0, 15.0
BASE_MIN, BASE_WRONG = 70.0, 30.0
COLLAPSE = 0.05
FOLD = {'primary': S03, 'reverse': 'pre'}
XFOLDS = {'s01→s02': 's02', 's02→s01': 's01'}


# Reading
def _jsonl(p):
    if not os.path.exists(p):
        return pd.DataFrame()
    d = pd.read_json(p, lines=True)
    if 'skipped' in d:
        d = d[d.skipped.ne(True)]
    return d


def _json(p):
    return json.load(open(p)) if os.path.exists(p) else None


def load(model, swap=None, xdir=None):
    """{'primary', 'reverse', 'xsess'}: (rows, meta); empty frame / None where absent."""
    swap, xdir = swap or SWAP, xdir or XDIR
    return {'primary': (_jsonl(os.path.join(swap, 'primary', f'prelim_{model}.jsonl')),
                        _json(os.path.join(swap, 'primary', f'prelim_{model}_meta.json'))),
            'reverse': (_jsonl(os.path.join(swap, 'reverse', f'prelim_{model}.jsonl')),
                        _json(os.path.join(swap, 'reverse', f'prelim_{model}_meta.json'))),
            'xsess': (_jsonl(os.path.join(xdir, f'prelim_{model}.jsonl')),
                      _json(os.path.join(xdir, f'prelim_{model}_meta.json')))}


# Cells
def pick(d, attack, config, calib, featset, fold, M=1):
    if d.empty:
        return d
    return d[(d.attack == attack) & (d.config == config) & (d.calib == calib) & (d.featset == featset) &
             (d.M == M) & (d.fold == fold)]


def cell(g):
    """One fold → dict(raw, eff, rec0, rec1, coll, n) in %, or None."""
    if g is None or g.empty:
        return None
    if len(g) != 1:
        raise ValueError(f'{len(g)} rows for one cell')
    r = g.iloc[0]
    acc = float(r.acc)
    recs = (r.rec0, r.rec1) if acc >= 0.5 else (1 - r.rec0, 1 - r.rec1)
    return dict(raw=100 * acc, eff=100 * max(acc, 1 - acc), rec0=float(r.rec0), rec1=float(r.rec1),
                coll=bool(min(recs) < COLLAPSE), n=int(r.n_test))


def verdict(c, baseline):
    """The rule in the module docstring. c: the swap cell; baseline: the s01→s02 and s02→s01 cells."""
    if c is None:
        return 'not run'
    base = [b for b in baseline if b is not None]
    if base and min(b['raw'] for b in base) < BASE_MIN:
        return 'unstable before the swap' if min(b['raw'] for b in base) <= BASE_WRONG else 'weak before the swap'
    if c['coll']:
        return 'collapsed'
    r = c['raw']
    if r >= DEVICE:
        return 'device'
    if r >= DEVICE_PART:
        return 'device (partial)'
    if r <= SLOT:
        return 'slot'
    if r <= SLOT_PART:
        return 'slot (partial)'
    return 'neither'


def transfer_index(c, baseline):
    """(raw − 50) / (mean baseline raw − 50); None without a cell or with a baseline under 55 %."""
    b = [x['raw'] for x in baseline if x is not None]
    if c is None or not b or np.mean(b) < 55:
        return None
    return (c['raw'] - 50) / (np.mean(b) - 50)


def label(model, v):
    """A pressure pair was not swapped: 'device' only says the session carried over."""
    if model not in PRESSURE:
        return v
    return {'device': 'carries over', 'device (partial)': 'carries over (partial)', 'slot': 'reversed',
            'slot (partial)': 'reversed (partial)'}.get(v, v)


def raw_text(c):
    """'raw (recall u1 / u2)', * when collapsed."""
    if c is None:
        return ''
    return f"{c['raw']:.1f} ({c['rec0']:.2f}/{c['rec1']:.2f})" + ('*' if c['coll'] else '')


def raw_num(c):
    return '' if c is None else f"{c['raw']:.1f}"


def eff_text(c):
    """'eff', with the raw beside it when below 50, * when collapsed (summarize_xsess.x_cell's format)."""
    if c is None:
        return ''
    return f"{c['eff']:.1f}" + (f" (raw {c['raw']:.1f})" if c['raw'] < 50 else '') + ('*' if c['coll'] else '')


def component(data, attack, config, calib, featset, M=1, mode='primary'):
    """(swap cell, [baseline cells s01→s02, s02→s01], verdict)."""
    c = cell(pick(data[mode][0], attack, config, calib, featset, FOLD[mode], M))
    base = [cell(pick(data['xsess'][0], attack, config, calib, featset, f, M)) for f in XFOLDS.values()]
    return c, base, verdict(c, base)


# Offsets
def decompose(pre, post):
    """(d_dev, d_slot) from the offset before (unit 1 in A) and after (unit 1 in B) the swap."""
    return (pre + post) / 2, (pre - post) / 2


def sign_rule(pre_vals, post_vals):
    """'kept' / 'flipped' (all pre share a sign, all post share one), 'unstable before' (pre signs differ),
    'mixed after' (post signs differ)."""
    sp, sq = set(np.sign(pre_vals)), set(np.sign(post_vals))
    if len(sp) != 1:
        return 'unstable before'
    if len(sq) != 1:
        return 'mixed after'
    return 'kept' if sp == sq else 'flipped'


def offsets_table(model, data):
    """Per rail: the offsets, the sign rule, and the decomposition (sessions and calibration segments)."""
    pm, xm = data['primary'][1], data['xsess'][1]
    off, xoff = pm['offsets_u1_minus_u2'], (xm or {}).get('offsets_u1_minus_u2', {})
    rows = []
    for r in (pm.get('rails') or ['temperature_C', 'pressure_Pa']):
        s01, s02, s03 = off['s01'][r], off['s02'][r], off[S03][r]
        c_pre, c_post = xoff.get('calib', {}).get(r), off.get('calib', {}).get(r)
        pre = (s01 + s02) / 2
        dev, slot = decompose(pre, s03)
        cdev, cslot = decompose(c_pre, c_post) if c_pre is not None and c_post is not None else (None, None)
        rows.append(dict(rail=r, s01=s01, s02=s02, s03=s03, calib_pre=c_pre, calib_post=c_post, drift=abs(s01 - s02),
                         dev=dev, slot=slot, cdev=cdev, cslot=cslot,
                         sign=sign_rule([s01, s02] + ([c_pre] if c_pre is not None else []),
                                        [s03] + ([c_post] if c_post is not None else []))))
    return rows


def aligned_sign(data, rail_prefix, calib='none', config='clean'):
    """Share of the non-tied time-aligned window pairs where unit 1 reads higher: s01, s02 (xsess folds), s03."""
    out = {}
    for name, (mode, fold) in {'s01': ('xsess', 's01'), 's02': ('xsess', 's02'), S03: ('primary', S03)}.items():
        d = data[mode][0]
        g = d[(d.attack == 'paired_level') & (d.config == config) & (d.calib == calib) & (d.fold == fold)] \
            if not d.empty else d
        col, eq = f'{rail_prefix}_frac_unit1_higher', f'{rail_prefix}_frac_equal'
        if len(g) != 1 or col not in g:
            out[name] = None
            continue
        e = float(g[eq].iloc[0]) if eq in g else 0.0
        out[name] = float(g[col].iloc[0]) / (1 - e) if e < 1 else None
    return out


def aligned_component(data, rail_prefix):
    """(s03 cell, [s01, s02 cells], verdict) for 'unit 1 keeps the side it held before the swap', in %."""
    a = aligned_sign(data, rail_prefix)
    if a['s01'] is None or a['s02'] is None or a[S03] is None:
        return None, [], 'not run'
    high = (a['s01'] + a['s02']) / 2 >= 0.5
    mk = lambda f: dict(raw=100 * (f if high else 1 - f), coll=False)   # noqa: E731
    c, base = mk(a[S03]), [mk(a['s01']), mk(a['s02'])]
    return c, base, verdict(c, base)


# Rate
def rate_cells(rate, model):
    """{(view, direction): cell} from swap/rate.jsonl rows of one model."""
    out = {}
    for _, r in rate[rate.model == model].iterrows():
        out[(r.test.replace('timestamps_', ''), r.direction)] = cell(pd.DataFrame([r]))
    return out


def rate_gaps(rate_meta, model):
    """{session: rate unit 1 − unit 2, Hz} and the decomposition (d_dev, d_slot) of that gap, or None."""
    m = (rate_meta or {}).get(model)
    if not m:
        return None
    r = {s: v['1'] - v['2'] for s, v in m['rates_hz'].items()}
    dev, slot = decompose((r['s01'] + r['s02']) / 2, r[S03])
    return dict(gap=r, dev=dev, slot=slot, rates=m['rates_hz'])


def rate_verdict(cells, view):
    c = cells.get((view, 'pre_s03'))
    return verdict(c, [cells.get((view, 's01s02')), cells.get((view, 's02s01'))])


# The document
def fmt(x, f='+.4g'):
    return '' if x is None else format(x, f)


def index_text(c, baseline):
    t = transfer_index(c, baseline)
    return '' if t is None else f'{t:+.2f}'


def aligned_summary(model, data):
    """Per channel 'rail verdict (s03 share %)', for the headline."""
    out = []
    for r, pre in rail_prefixes(model, data):
        c, _, v = aligned_component(data, pre)
        out.append(f"{r} {label(model, v)}" + ('' if c is None else f" ({c['raw']:.0f})"))
    return '; '.join(out)


def rail_prefixes(model, data):
    rails = data['primary'][1].get('rails') or ['temperature_C', 'pressure_Pa']
    pref = {'temperature_C': 'T', 'pressure_Pa': 'P'} if model in PRESSURE else {r: r for r in rails}
    return [(r, pref[r]) for r in rails]


def headline(models, datas, rate):
    L = ['## Headline: train s01 + s02 (before), test s03_swapped (after)\n',
         'Raw accuracy % against the UNIT labels (per-class recall unit 1 / unit 2) [transfer index]: ≈ 100 [+1] '
         'follows the device, ≈ 0 [−1] the slot. Verdicts as in the rule above. The pressure pairs were not swapped: '
         'for them "carries over" only says the fingerprint survived the change of session. Aligned: per channel, '
         'the verdict on "unit 1 reads higher" and the s03 share (%) on unit 1\'s pre-swap side.\n',
         '| model | swapped | shape (clean) | verdict | level (clean, uncalibrated) | verdict | aligned stream per channel '
         '| offset sign | both, calib train | fixed defence, eff | defence M=16, eff | count (time stamps) | '
         'steps (time stamps) |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for m in models:
        data = datas[m]
        if data['primary'][1] is None:
            L.append(f'| {m} | not run |' + ' |' * 11)
            continue
        fixed = FIXED.get(m, G_FIXED)
        sh = component(data, 'per_window', 'clean', 'train', 'shape')
        lv = component(data, 'per_window', 'clean', 'none', 'level')
        both = cell(pick(data['primary'][0], 'per_window', 'clean', 'train', 'both', S03))
        dfd = cell(pick(data['primary'][0], 'per_window', fixed, 'train', 'both', S03))
        p16 = cell(pick(data['primary'][0], 'persist', fixed, 'train', 'both', S03, 16))
        signs = ', '.join(sorted({o['sign'] for o in offsets_table(m, data)}))
        rc = rate_cells(rate, m) if not rate.empty else {}
        rt = []
        for v in ('count', 'steps'):
            c = rc.get((v, 'pre_s03'))
            base = [rc.get((v, 's01s02')), rc.get((v, 's02s01'))]
            idx = index_text(c, base)
            rt.append('' if c is None else raw_text(c) + (f' [{idx}]' if idx else '') + f' — {label(m, rate_verdict(rc, v))}')
        cs = [raw_text(x[0]) + (f' [{index_text(x[0], x[1])}]' if index_text(x[0], x[1]) else '') for x in (sh, lv)]
        L.append(f"| {m} | {'no' if m in PRESSURE else 'yes'} | {cs[0]} | {label(m, sh[2])} | {cs[1]} | "
                 f"{label(m, lv[2])} | {aligned_summary(m, data)} | {signs} | {raw_text(both)} | {eff_text(dfd)} | "
                 f"{eff_text(p16)} | {rt[0]} | {rt[1]} |")
    return '\n'.join(L) + '\n'


def brief(models, datas, rate):
    """The swapped models grouped by verdict, per component (generated from the same cells as the tables)."""
    groups = {}
    for m in models:
        data = datas[m]
        if m in PRESSURE or data['primary'][1] is None:
            continue
        add = lambda comp, v, who=m: groups.setdefault(comp, {}).setdefault(v, []).append(who)   # noqa: E731
        add('shape features (clean, per window)', component(data, 'per_window', 'clean', 'train', 'shape')[2])
        add('level features (clean, uncalibrated, per window)', component(data, 'per_window', 'clean', 'none', 'level')[2])
        for r, pre in rail_prefixes(m, data):
            add('aligned stream, per channel', aligned_component(data, pre)[2], f'{m} {r}')
        rc = rate_cells(rate, m) if not rate.empty else {}
        for v in ('count', 'steps'):
            if (v, 'pre_s03') in rc:
                add(f'time stamps, {v}', rate_verdict(rc, v))
    order = ['device', 'device (partial)', 'neither', 'slot (partial)', 'slot', 'collapsed', 'weak before the swap',
             'unstable before the swap', 'not run']
    L = ['## In brief: the 15 swapped models by verdict\n']
    for comp, d in groups.items():
        L.append(f'- **{comp}**: ' + '; '.join(f"{v}: {', '.join(d[v])}" for v in order if v in d) + '.')
    return '\n'.join(L) + '\n'


def section(model, data, rate, rate_meta=None):
    pr, pm = data['primary']
    if pm is None:
        return f'## {model}\n\nnot run\n'
    xr, xm = data['xsess']
    rv, rm = data['reverse']
    L = [f"## {model}" + (' (not swapped)' if model in PRESSURE else '') +
         (' (chip-paced: index domain)' if pm.get('paced') == 'chip' else '') + '\n']
    notes = pm['session_notes']
    L.append('Data: ' + '; '.join(f"{s} {n['inventory']['1']['samples']:,} / {n['inventory']['2']['samples']:,} "
                                  f"samples, {n['inventory']['1']['span_h']:.1f} h" for s, n in notes.items()) +
             '. Slots (unit: slot) per session: ' +
             '; '.join(f"{s} {', '.join(f'{u}:{v}' for u, v in sorted(d.items()))}" for s, d in pm['slots'].items() if d) +
             '.\n')
    L.append('| channel | s01 | s02 | s03 | calib 19 Oct | calib 24 Oct | sign | d_dev (sessions) | d_slot (sessions) | '
             '|s01 − s02| | d_dev (calib) | d_slot (calib) |')
    L.append('|---|' + '---|' * 11)
    for o in offsets_table(model, data):
        L.append(f"| {o['rail']} | {fmt(o['s01'])} | {fmt(o['s02'])} | {fmt(o['s03'])} | {fmt(o['calib_pre'])} | "
                 f"{fmt(o['calib_post'])} | {o['sign']} | {fmt(o['dev'])} | {fmt(o['slot'])} | {fmt(o['drift'], '.4g')} | "
                 f"{fmt(o['cdev'])} | {fmt(o['cslot'])} |")
    L.append('')
    cfgs = [c for c in (P_CFGS if model in PRESSURE else G_CFGS) if c in set(pr.config)]
    calibs = [c for c in ('none', 'calibseg', 'train') if c in set(pr.calib)]
    L.append('### Per-window adversary, raw % (recall u1/u2), train s01 + s02 → test s03\n')
    L.append('| config | calibration | featset | s03 | s01→s02 raw | s02→s01 raw | index | verdict | '
             'reverse s03→s01+s02 |')
    L.append('|---|---|---|---|---|---|---|---|---|')
    for cfg in cfgs:
        for cal in calibs:
            for fs in ('shape', 'level', 'both'):
                c, base, v = component(data, 'per_window', cfg, cal, fs)
                rc = cell(pick(rv, 'per_window', cfg, cal, fs, 'pre')) if not rv.empty else None
                L.append(f"| {cfg} | {cal} | {fs} | {raw_text(c)} | {raw_num(base[0])} | {raw_num(base[1])} | "
                         f"{index_text(c, base)} | {label(model, v)} | {raw_text(rc)} |")
    L.append('')
    Ms = sorted(set(pr[pr.attack == 'persist'].M))
    L.append('### Persistent observer, calibration = training data, effective % (raw when below 50)\n')
    L.append('| config | featset | ' + ' | '.join(f'M={M} s03 | M={M} s01→s02 | M={M} s02→s01' for M in Ms) + ' |')
    L.append('|---|---|' + '---|' * (3 * len(Ms)))
    for cfg in cfgs:
        for fs in ('shape', 'both'):
            cells_ = []
            for M in Ms:
                cells_.append(eff_text(cell(pick(pr, 'persist', cfg, 'train', fs, S03, M))))
                cells_ += [eff_text(cell(pick(xr, 'persist', cfg, 'train', fs, f, M))) for f in XFOLDS.values()]
            L.append(f'| {cfg} | {fs} | ' + ' | '.join(cells_) + ' |')
    L.append('')
    L.append('### Aligned stream: share of non-tied time-aligned window pairs where unit 1 reads higher, % '
             '(clean, uncalibrated)\n')
    L.append('| channel | s01 | s02 | s03 | verdict |')
    L.append('|---|---|---|---|---|')
    for r, pre in rail_prefixes(model, data):
        a = aligned_sign(data, pre)
        L.append(f"| {r} | " + ' | '.join('' if a[s] is None else f'{100 * a[s]:.1f}' for s in ('s01', 's02', S03)) +
                 f' | {label(model, aligned_component(data, pre)[2])} |')
    L.append('')
    if not rate.empty and (rate.model == model).any():
        rc = rate_cells(rate, model)
        g = rate_gaps(rate_meta, model)
        if g:
            L.append('Sample rate per unit (Hz, monotonic clock over the longest run): ' + '; '.join(
                f"{s} {v['1']:.4f} / {v['2']:.4f} (u1 − u2 {g['gap'][s]:+.4f})" for s, v in g['rates'].items()) +
                f". Gap decomposition: d_dev {g['dev']:+.4f}, d_slot {g['slot']:+.4f} Hz.\n")
        L.append('### Time-stamp-only adversary, raw % (recall u1/u2)\n')
        L.append('| view | s01→s02 | s02→s01 | s01+s02→s03 | s03→s01+s02 | index | verdict |')
        L.append('|---|---|---|---|---|---|---|')
        for v in ('count', 'steps', 'all'):
            L.append(f'| {v} | ' + ' | '.join(raw_text(rc.get((v, d))) for d in ('s01s02', 's02s01', 'pre_s03', 's03_pre'))
                     + f" | {index_text(rc.get((v, 'pre_s03')), [rc.get((v, 's01s02')), rc.get((v, 's02s01'))])}"
                     + f' | {label(model, rate_verdict(rc, v))} |')
        L.append('')
    return '\n'.join(L)


DESIGN = """## Design choices (each one a decision, stated)

1. **Split.** Train on s01 + s02 (before the swap), test on s03_swapped (after): `swap_eval.py --mode primary`, the
   test fold s03 only. The folds "test s01" and "test s02" are not run: with three labels they would train on a mix
   of pre- and post-swap data. The reverse (train s03, test s01 + s02 pooled) is `--mode reverse` (column "reverse"
   where it ran).
2. **Windows.** s01 up to its cutoff (22 Oct, 09:03:35.600 UTC), s02 from 16:28 UTC (both as cross_session.py), s03
   from its start + 30 min (20:20:30.852 UTC, the s02 settling rule; no copy ran during s03).
3. **Labels and metric.** Unit labels throughout; the discriminator is the RAW accuracy on s03 with both per-class
   recalls. Effective accuracy only where the question is whether a defence holds.
4. **Calibrations.** `none`; `train` = mean of the s01 and s02 offsets (apx `offset_constants` over the two training
   sessions, the xsess convention); `calibseg` = calib_20261024 (after the swap, first 30 min dropped) on all three
   sessions. Shape features are blind to all three; for the level, `none` is the test (same sign after the swap ≈
   100 %, flipped ≈ 0 %), `train` turns a slot-bound offset into a doubled, flipped one, and `calibseg` says little
   about device against slot. Constants rounded to each channel's lattice, as within s01.
5. **Pipelines.** The within-s01 `run_task`s unchanged, loaded through cross_session.py's loaders; pooled over the three
   sessions: noise floor σ, value lattice, chip-paced window length. These defence parameters are estimated with the
   test session included, so "16σ" is a fixed multiplier, not a fixed step: AGS02MA's is 0.552 MΩ within s01, 0.804
   across s01 ↔ s02 and 0.953 here. The run with the parameters frozen on the training sessions is
   `frozen_eval.py`. Identity self-check: `swap_eval.py --self-check`
   in s01/s02 mode reproduced the stored xsess rows of BMP280 (180/180), SGP40 (120/120) and LTR390 (80/80)
   (`swap/selfcheck.log`).
6. **Slots asserted.** `check_swap_record` (run.json of every run of s01, s02, both calibration segments and s03: 15
   models with unit 2 in slot A after the swap, the pressure pairs never swapped, calib_20261024's
   `swapped_since_last_run` = the 15) and `check_slots` (every chunk's slot against its run's map) run before every job.
7. **Configs.** clean and the fixed defences only: pressure hyb_0.25 and hyb_0.35 (Δ_P = σ_P), the others
   hyb_k16; persistent observer M ∈ {16, 64, 128} inside each task. One RF seed.
8. **Chip-paced models** in the index domain, as within s01; their rate is the time-stamp adversary's (`swap_rate.py`:
   prelim_rate's windows and views, four directions; TMAG5273 left out, ≈ 150 M rows).
9. **Pressure pairs** were not swapped: the control. "carries over" = the fingerprint survived the change of
   session; it cannot separate device from slot.
"""


NOTES = """## Reading (every number below is a cell of the tables further down)

- **Labels track the chips.** The sample count of the chip-paced models follows the device: LIS3DH, MSA311, LIS3MDL
  100 % raw on s03, ADXL343 80.7 %; ENS160's rate gap keeps its sign (−4.4 / −4.3 / −4.0 mHz).
- **The chip's**: the three accelerometers in shape, level and rate (99.8–100 % raw); only MSA311's x offset follows
  the slot (d_slot −0.029 g against d_dev +0.019 g), as a tilted bench spot would (the tilt was not measured).
  AGS02MA everywhere (level 99.3, shape 83.7, aligned 100 %). ENS160's shape (93.3). The magnetometers' shape
  (MLX90393 93.2, LIS3MDL 75.8) and their temperature offsets (MLX90393 +3.09 → +3.02 °C).
- **The position's**: the light shape (VEML7700 6.6 %, TSL2591 7.5 % raw against 93–95 % across s01 ↔ s02); the
  magnetic field level (MLX90393 level 0.0 %, all three axes flipped; LIS3MDL x and z, d_slot +106 / −88 µT);
  LTR390's light level (unit 1 lower in 100 % of s03 pairs) and its RATE: unit 1 − unit 2 +13.6 / +11.8 mHz before,
  −10.5 after (d_slot +11.6, d_dev +1.1 mHz): the rate gap follows the slot. That its 76 % count adversary within s01
  read the position rather than the trim is a hypothesis: the count classifier transfers between s01 and s02 at only
  55.0 / 52.6 %, weak before the swap by the rule.
- **TMAG5273**: shape and level follow the device (100 % raw each): its chip offset on x (d_dev −212 µT) outweighs
  the slot part on z (d_slot +105 µT, the sign flips), so a level adversary reads the chip here, unlike MLX90393.
- **Mixed**: LIS3MDL's y offset is the chip's (d_dev +52 µT); APDS9960 per channel (proximity and blue device, clear
  and green slot); SGP40's shape 21.9 % raw with unit-2 recall 0.00 (unit 2 read as unit 1, the slot it now holds).
- **No answer**: VL53L0X (its offset reversed between s01 and s02; s03's −0.41 mm lies between −2.74 and +2.76);
  VCNL4040 (no per-window fingerprint before the swap; its aligned sign and its step jitter follow the device).
- **Time stamps, steps** (bus scheduling): below 50 % after the swap on MLX90393, TSL2591, VEML7700, SGP40, VL53L0X
  (index ≈ −1, baselines 55–64 %: under the rule's 70 %, so "weak" by the rule); VCNL4040's follows the device.
- **Light calibrated level**: with the pre-swap offsets removed (calib train) the 16σ-defended level features alone
  read 84.1 % (VEML7700) and 75.7 % (LTR390) raw, device (partial) (shape + level: 83.6 / 76.4). A chip gain left after an offset calibration would do this
  (the gain was not measured); the same may be why the offset calibration raises the level adversary within s01.
- **For the defence**: what 16σ leaves on MLX90393 is the position's field (M = 16 raw 0.0 %); on LIS3DH and AGS02MA
  the residual is the chip's (97.2 / 91.5 % raw per window). ADXL343's 81.2 % has no defended baseline (50.1 both
  ways across s01 ↔ s02, weak before the swap), and its 16σ step is not the one of that run (design choice 5). A
  slot-bound "fingerprint" names the place, not the sensor.
- **Pressure pairs (control)** carry over: MS5607 shape 97.9 % (98.2 across s01 ↔ s02), aligned sign 100 % in every
  session, the fixed defence per window at 50–58 %. s03 behaves as an ordinary session for the unswapped pairs.
- **Reverse** (train s03 → test s01 + s02; pressure and host-paced only) agrees on TSL2591's shape (9.3 %), MLX90393's
  level (0.0 %) and shape (91.0 %), SGP40's shape (24.4 %), AGS02MA (99.3 / 98.6 %) and the pressure pairs. It does
  not confirm VEML7700's shape (45.7 %, unit-2 recall 0.05: near collapse, trained on one session), and APDS9960's
  and VCNL4040's level classifiers collapse there: those three verdicts rest on the primary direction alone.
- **Limits**: one swap, one session after it, one RF seed; calib_20261024 ran after dark, so its offsets say nothing
  for the light models; the reverse direction ran for pressure and the host-paced models only.
"""


def main(models=None, out=os.path.join(HERE, 'swap_summary.md')):
    models = models or MODELS
    datas = {m: load(m) for m in models}
    rate = _jsonl(os.path.join(SWAP, 'rate.jsonl'))
    meta = next((d['primary'][1] for d in datas.values() if d['primary'][1]), None)
    windows = '; '.join(f"{s}: {n['window']}" for s, n in meta['session_notes'].items()) if meta else 'no output yet'
    doc = ['# Position-swap evaluation: s01 + s02 → s03_swapped\n',
           f'Sessions and analysed windows: {windows}.\n',
           NOTES, DESIGN,
           '## The verdict rule\n\nThe verdict rule' + __doc__.split('The verdict rule', 1)[1].split('Usage:', 1)[0].rstrip() + '\n',
           brief(models, datas, rate), headline(models, datas, rate)]
    rate_meta = _json(os.path.join(SWAP, 'rate_meta.json'))
    doc += [section(m, datas[m], rate, rate_meta) for m in models]
    open(out, 'w').write('\n'.join(doc))
    print(out)
    return out


if __name__ == '__main__':  # pragma: no cover
    main([a for a in sys.argv[1:] if not a.startswith('--')] or None)
