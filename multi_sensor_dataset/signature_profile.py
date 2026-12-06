#!/usr/bin/env python3
"""
signature_profile.py: the device signature of each model, where it lies, what it looks like, what the forest reads

The result rows say HOW MUCH of each model's fingerprint survives a defence; this script says WHAT the
fingerprint is, per model: the rail it sits in, level against shape, the feature families and
the wavelet band the forest keys on, whether it is a per-window texture or a slow level that only accumulates, and
the same views on the defended stream, so the difference is what the defence removed.

Everything comes from the evaluation pipeline itself, nothing re-typed: `frozen_eval.setup` loads the evaluation and
sets the pipeline's module state; the stream, windows and features of every (config, fold) are the pipeline's own
`build_stream` (prelim_pressure / prelim_generic; the gain variant swaps `prelim_generic.constants` for
`gain_calib.constants` in the forked worker, as gain_calib.py does); the forest is `apx_pipeline.rf` (seed 2107491,
100 trees, min leaf 2); the step of a σ-dependent config is frozen on the fold's training data (frozen_eval.fold_params).
Before anything is read off a stream its per-window shape / level / both rows are recomputed and must equal the
reference rows — the pooled run for `clean`, frozen/<eval>/ for the defence, gain_calib/<eval>/ for the gain
variant — on acc, n_test and n_correct, or the model is refused (`Mismatch`, the vote observer's rule).

Configs per model and evaluation (`configs_of`):
  clean_none   the clean stream, offsets kept: uncalibrated level, shape (shape is blind to the offset)
  hyb_train    the fixed defence (hyb_k16; pressure hyb_0.35), offset calibration from the training data
  gain_train   the same defence with offset + gain calibration, where gain calibration exists (gain_calib.MODELS + AGS02MA)
The calibration-alone step (`clean` / `train`) is quoted from the pooled rows by the summary, not rebuilt.

Per (config, fold), from the feature matrix X of the pipeline (test = the held-out fold, train = the rest):
  featset      per-window forest on shape / level / both (the reproduction check);
  by_rail      the same three on one rail's features at a time: which channel carries the signature;
  by_family    one feature family at a time across rails — statistics (std, var, skew, kurtosis, iqr, autocorr_1/2),
               hjorth, entropy (perm_entropy, spectral_entropy), spectral (peak_freq), wavelet (all bands), level;
  by_band      one wavelet band at a time (energy + entropy, across rails): cs[0] = cA4 (0 – fs/32), cs[1] = cD4
               (fs/32 – fs/16), cs[2] = cD3 (fs/16 – fs/8), cs[3] = cD2 (fs/8 – fs/4), cs[4] = cD1 (fs/4 – fs/2);
               the decomposition level is 4 for every window length here (≥ 256 samples);
  importance   the `both` forest's impurity importance, and permutation importance on the held-out windows (a
               subsample of PERM_N, PERM_REPEATS repeats) scored by EFFECTIVE accuracy — after the swap a forest can
               be consistently wrong (raw well below 50 %), and the plain accuracy scorer would then give the slot
               features a negative importance; both importances summed by family and by rail;
  top          the TOP_N features by permutation importance plus the TOP_N by impurity (impurity says where the
               forest splits in training, permutation what the held-out session pays for): each with both
               importances, a single-feature forest (raw and effective), a one-split stump (threshold, which unit
               sits above it, its accuracy), per-unit quantiles and a histogram on the held-out fold, and for the
               first PD_N by permutation a partial-dependence curve of the `both` forest, so the profile can say "the
               forest looks at X and splits at Y";
  consecutive  features averaged over M ADJACENT windows of one chunk and unit (M in M_CONSEC), a forest trained on
               the training groups: the slow-level / drift view. It is not a longer window (the features are the
               window's); read beside `persist_ref`, the random-group observer at the same M (the
               reference rows), where consecutive > random at equal M marks a temporally coherent residual.
From a second pass over the same defended stream (`stream_views`, the defence recomputed with the pipeline's
primitives): per unit and rail on the held-out fold, the mean one-sided Welch PSD on the pipeline's window grid (Hann,
density; given in Hz AND in cycles per sample: a chip-paced model's forest sees index-domain windows and the units'
rates differ, so cycles per sample is what it sees), the offset (mean), the noise floor (std of first differences /
√2, campaign_data.noise_floor's formula) and the flat-window fraction, plus one aligned pair of example windows (the
two units at the test fold's median window time) and a histogram of the per-window levels.

Evaluations: identity (s01 ↔ s02, same layout) and primary (s01 + s02 → s03_swapped). The slot reading (raw accuracy
below 50 after the swap) applies to the 15 swapped models only; the pressure pairs were not swapped
(swap_eval.check_swap_record). In primary a fitted gain is the chip's times the slot's (gain_calib.py).

Usage:  python signature_profile.py EVAL [MODEL ...] [--workers N]
Output: signature/profiles/<EVAL>/<MODEL>/<ckey>__<fold>.json (one per task) and
        signature/profiles/<EVAL>/<MODEL>/_meta.json (the loader's meta + the frozen parameters per fold)
"""
import os
import sys
import json
import time
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd
from scipy.signal import get_window
from sklearn.inspection import permutation_importance, partial_dependence
from sklearn.tree import DecisionTreeClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import frozen_eval as F                      # noqa: E402
import gain_calib as G                       # noqa: E402

PG, PP, S, A, E, C = F.PG, F.PP, F.S, F.PG.A, F.E, F.C
EVALS = ['identity', 'primary']
FIXED = {'pressure': 'hyb_0.35', 'generic': 'hyb_k16'}
FEATSETS = ['shape', 'level', 'both']
GAIN_MODELS = ['VEML7700', 'LTR390', 'AGS02MA']              # the models with a gain calibration
PRIORITY = ['BMP280', 'MS5607', 'LPS22HB', 'LIS3DH', 'LTR390', 'VEML7700', 'AGS02MA', 'LIS3MDL']   # first in the queue
HEAVY = ['ENS160', 'LTR390', 'LIS3MDL', 'ADXL343', 'MSA311', 'LIS3DH', 'TMAG5273']
OUT = os.path.join(HERE, 'signature', 'profiles')
FAMILIES = ['statistics', 'hjorth', 'entropy', 'spectral', 'wavelet']
BANDS = {0: 'cA4 (0 – fs/32)', 1: 'cD4 (fs/32 – fs/16)', 2: 'cD3 (fs/16 – fs/8)', 3: 'cD2 (fs/8 – fs/4)',
         4: 'cD1 (fs/4 – fs/2)'}
BAND_EDGES = {0: (0, 1 / 32), 1: (1 / 32, 1 / 16), 2: (1 / 16, 1 / 8), 3: (1 / 8, 1 / 4), 4: (1 / 4, 1 / 2)}   # × fs
M_CONSEC = [4, 16, 64]
MIN_GROUPS = 10                              # prelim_generic's rule for a persist row
COLLAPSE = 0.05                              # summarize_swap's rule: a (possibly inverted) per-class recall below it
TOP_N, PD_N = 10, 3
PERM_N, PERM_REPEATS = 3000, 5
PD_TRAIN_N, PD_GRID = 2000, 20
HIST_BINS, PSD_BANDS, EXAMPLE_POINTS = 30, 200, 1024
RESUME_KEYS = ('n_chunks', 'n_calib_chunks', 'noise_floor', 'signature')   # a resume must see the input its profiles saw

# set before each pool is forked, inherited by the workers
ST = None
REF = {}
TAG = {}


class Mismatch(RuntimeError):
    """A recomputed per-window row differs from its reference: the pipeline is not the reference one."""


# Names
def kind(model):
    return 'pressure' if model in S.PRESSURE else 'generic'


def workers_of(model):
    return 3 if model in HEAVY else (9 if kind(model) == 'pressure' else 8)


def configs_of(model):
    """[(ckey, config name, calib, calib_kind)] of a model."""
    fixed = FIXED[kind(model)]
    out = [('clean_none', 'clean', 'none', 'none'), ('hyb_train', fixed, 'train', 'offset')]
    if model in GAIN_MODELS:
        out.append(('gain_train', fixed, 'train', 'gain'))
    return out


def family(feature):
    """The family of a shape feature name (the extractor's keys)."""
    if feature.startswith('wavelet_'):
        return 'wavelet'
    if feature.startswith('hjorth_'):
        return 'hjorth'
    if feature in ('perm_entropy', 'spectral_entropy'):
        return 'entropy'
    if feature == 'peak_freq':
        return 'spectral'
    if feature in ('std', 'var', 'skew', 'kurtosis', 'iqr', 'autocorr_1', 'autocorr_2'):
        return 'statistics'
    raise ValueError(feature)


def band_of(feature):
    return int(feature.rsplit('_', 1)[1]) if feature.startswith('wavelet_') else None


def column_map(cols, prefix):
    """{column: dict(rail, kind shape|level, feature, family, band)} from the pipeline's naming
    (`<prefix>_<feature>` for shape, `<prefix>L_<key>` for level); prefix = {rail: prefix}."""
    out = {}
    by_len = sorted(prefix, key=lambda r: -len(prefix[r]))
    for c in cols:
        for r in by_len:
            p = prefix[r]
            if c.startswith(p + 'L_'):
                out[c] = dict(rail=r, kind='level', feature=c[len(p) + 2:], family='level', band=None)
                break
            if c.startswith(p + '_'):
                f = c[len(p) + 1:]
                out[c] = dict(rail=r, kind='shape', feature=f, family=family(f), band=band_of(f))
                break
        else:
            raise ValueError(f'column {c!r} matches no rail prefix in {prefix}')
    return out


def subsets(cmap):
    """The column subsets evaluated one at a time: featset, by_rail, by_family, by_band."""
    cols = list(cmap)
    shape = [c for c in cols if cmap[c]['kind'] == 'shape']
    level = [c for c in cols if cmap[c]['kind'] == 'level']
    rails = list(dict.fromkeys(cmap[c]['rail'] for c in cols))
    out = dict(featset=dict(shape=shape, level=level, both=shape + level), by_rail={}, by_family={}, by_band={})
    for r in rails:
        s = [c for c in shape if cmap[c]['rail'] == r]
        l = [c for c in level if cmap[c]['rail'] == r]
        out['by_rail'][r] = dict(shape=s, level=l, both=s + l)
    for fam in FAMILIES:
        out['by_family'][fam] = [c for c in shape if cmap[c]['family'] == fam]
    out['by_family']['level'] = level
    for b in BANDS:
        out['by_band'][str(b)] = [c for c in shape if cmap[c]['band'] == b]
    return out


# The reference rows
def reference_path(eval_, model, ckey):
    if ckey == 'gain_train':
        return os.path.join(G.OUT, eval_, f'gain_{model}.jsonl')
    if ckey == 'clean_none':
        return os.path.join(F.POOLED_OUT[eval_], f'prelim_{model}.jsonl')
    return os.path.join(F.FROZEN_OUT, eval_, f'prelim_{model}.jsonl')


def reference_rows(eval_, model, ckey, config, calib):
    """{(ckey, fold, attack, featset, M): row} of the per_window and persist rows of one config and calibration."""
    out = {}
    for l in open(reference_path(eval_, model, ckey)):
        if not l.strip():
            continue
        r = json.loads(l)
        if ckey == 'gain_train' and r.get('calib_kind') != 'gain':
            continue
        if r['config'] == config and r['calib'] == calib and r['attack'] in ('per_window', 'persist'):
            out[(ckey, r['fold'], r['attack'], r['featset'], int(r['M']))] = r
    return out


def same(row, ref, tol=1e-12):
    return abs(float(row['acc']) - float(ref['acc'])) <= tol and int(row['n_test']) == int(ref['n_test']) \
        and int(row['n_correct']) == int(ref['n_correct'])


def skipped(ref):
    return ref is None or bool(ref.get('skipped'))


# Forests
def fit(X_tr, y_tr, seed):
    return A.rf(seed).fit(X_tr, y_tr)


def score(clf, X_te, y_te):
    """apx_pipeline.fit_eval's metric block for a fitted forest."""
    pred = clf.predict(X_te)
    acc = float(np.mean(pred == y_te))
    rec0 = float(np.mean(pred[y_te == 0] == 0)) if (y_te == 0).any() else 0.0
    rec1 = float(np.mean(pred[y_te == 1] == 1)) if (y_te == 1).any() else 0.0
    return dict(acc=acc, eff=A.effective(acc), rec0=rec0, rec1=rec1, n_test=int(len(y_te)),
                n_correct=int((pred == y_te).sum()))


def fit_eval(X_tr, y_tr, X_te, y_te, seed):
    """apx_pipeline.fit_eval, or None for an empty column set."""
    if X_tr.shape[1] == 0:
        return None
    return A.fit_eval(X_tr, y_tr, X_te, y_te, seed)


def eff_scorer(clf, X, y):
    return A.effective(float(np.mean(clf.predict(X) == y)))


def subsample(n, k, rng):
    """k indices out of n without replacement (all of them when n <= k), sorted."""
    return np.arange(n) if n <= k else np.sort(rng.choice(n, k, replace=False))


def importances(clf, cols, cmap, X_te, y_te, seed):
    """Impurity importance of the fitted forest, permutation importance on a held-out subsample (effective
    accuracy), each as {column: value} and summed by family and by rail."""
    rng = np.random.RandomState(seed)
    sub = subsample(len(y_te), PERM_N, rng)
    pi = permutation_importance(clf, X_te[sub], y_te[sub], scoring=eff_scorer, n_repeats=PERM_REPEATS,
                                random_state=seed, n_jobs=1)
    imp = {c: float(v) for c, v in zip(cols, clf.feature_importances_)}
    perm = {c: dict(mean=float(m), std=float(s)) for c, m, s in zip(cols, pi.importances_mean, pi.importances_std)}
    out = dict(impurity=imp, permutation=perm, perm_n_test=int(len(sub)), perm_repeats=PERM_REPEATS,
               perm_scorer='effective accuracy', by_family={}, by_rail={})
    for key in ('family', 'rail'):
        groups = dict.fromkeys(cmap[c][key] for c in cols)
        out[f'by_{key}'] = {g: dict(impurity=float(sum(imp[c] for c in cols if cmap[c][key] == g)),
                                    permutation=float(sum(perm[c]['mean'] for c in cols if cmap[c][key] == g)))
                            for g in groups}
    return out


def stump(x_tr, y_tr, x_te, y_te, seed):
    """One split on one feature: its threshold, which unit the forest would call above it, raw and effective
    accuracy on the held-out fold."""
    t = DecisionTreeClassifier(max_depth=1, random_state=seed).fit(x_tr.reshape(-1, 1), y_tr)
    thr = float(t.tree_.threshold[0]) if t.tree_.node_count > 1 else None
    pred = t.predict(x_te.reshape(-1, 1))
    acc = float(np.mean(pred == y_te))
    right = t.tree_.children_right[0]                   # the node of the values above the threshold
    above = None if thr is None else int(t.classes_[np.argmax(t.tree_.value[right])]) + 1
    return dict(threshold=thr, above_is_unit=above, acc=acc, eff=A.effective(acc))


QUANTILES = [1, 5, 25, 50, 75, 95, 99]


def per_unit_distribution(x, y, bins=HIST_BINS):
    """Quantiles per unit and a shared-edge histogram (edges at the 0.5–99.5 % range of all values)."""
    lo, hi = np.percentile(x, [0.5, 99.5])
    if hi <= lo:
        lo, hi = float(np.min(x)), float(np.max(x))
    if hi <= lo:
        hi = lo + 1.0
    edges = np.linspace(lo, hi, bins + 1)
    out = dict(edges=edges.tolist(), quantiles_pct=QUANTILES)
    for u in (0, 1):
        v = x[y == u]
        out[f'u{u + 1}'] = np.histogram(v, edges)[0].tolist() if len(v) else [0] * bins
        out[f'q_u{u + 1}'] = np.percentile(v, QUANTILES).tolist() if len(v) else None
    return out


def top_order(imp, cols):
    """The TOP_N columns by permutation importance (held-out), then any of the TOP_N by impurity not among them:
    impurity says where the forest splits in training, permutation what the held-out session actually pays for."""
    by_perm = sorted(cols, key=lambda c: -imp['permutation'][c]['mean'])[:TOP_N]
    by_imp = sorted(cols, key=lambda c: -imp['impurity'][c])[:TOP_N]
    return list(dict.fromkeys(by_perm + by_imp)), {c: i + 1 for i, c in enumerate(by_perm)}, \
        {c: i + 1 for i, c in enumerate(by_imp)}


def top_features(clf, cols, cmap, imp, X_tr, y_tr, X_te, y_te, seed):
    """The top columns (`top_order`) with everything needed about each; the partial dependence for the
    first PD_N by permutation."""
    order, rank_perm, rank_imp = top_order(imp, cols)
    rng = np.random.RandomState(seed)
    sub = subsample(len(y_tr), PD_TRAIN_N, rng)
    out = []
    for rank, c in enumerate(order):
        j = cols.index(c)
        d = dict(column=c, rank=rank + 1, rank_perm=rank_perm.get(c), rank_imp=rank_imp.get(c), **cmap[c],
                 impurity=imp['impurity'][c], permutation=imp['permutation'][c],
                 single=A.fit_eval(X_tr[:, [j]], y_tr, X_te[:, [j]], y_te, seed),
                 stump=stump(X_tr[:, j], y_tr, X_te[:, j], y_te, seed),
                 test=per_unit_distribution(X_te[:, j], y_te), train_quantiles={
                     f'u{u + 1}': np.percentile(X_tr[y_tr == u, j], QUANTILES).tolist() for u in (0, 1)})
        if rank < PD_N:
            try:
                pdp = partial_dependence(clf, X_tr[sub], [j], grid_resolution=PD_GRID, kind='average')
                d['pd'] = dict(grid=np.asarray(pdp['grid_values'][0]).tolist(),
                               p_unit2=np.asarray(pdp['average'][0]).tolist(), n_train=int(len(sub)))
            except ValueError as e:                  # a feature flat on ≥ 90 % of the training windows: no grid
                d['pd'] = None
                d['pd_skipped'] = str(e)
        out.append(d)
    return out


def consecutive_groups(meta, M):
    """[(window indices, device, session)]: M adjacent windows (by t0, then window index) of one chunk and unit."""
    out = []
    for (ci, dev, ses), sub in meta.groupby(['chunk', 'device', 'session']):
        idx = sub.sort_values(['t0', 'idx'], kind='stable').index.values
        for i in range(0, len(idx) - M + 1, M):
            out.append((idx[i:i + M], dev, ses))
    return out


def consecutive(Xv, meta, fold, seed):
    """{featset: {M: fit_eval + n_groups_train/test}} of forests on features averaged over M adjacent windows."""
    out = {}
    groups = {M: consecutive_groups(meta, M) for M in M_CONSEC}
    for fs, X in Xv.items():
        out[fs] = {}
        for M in M_CONSEC:
            g = groups[M]
            Xg = np.array([X[idx].mean(axis=0) for idx, _, _ in g]) if g else np.zeros((0, X.shape[1]))
            yg = np.array([d for _, d, _ in g], int)
            sg = np.array([s for _, _, s in g])
            te = sg == fold
            tr = ~te
            cell = dict(n_groups_test=int(te.sum()), n_groups_train=int(tr.sum()))
            if te.sum() < MIN_GROUPS or len(np.unique(yg[te])) < 2 or len(np.unique(yg[tr])) < 2:
                out[fs][str(M)] = dict(cell, skipped=True)
                continue
            out[fs][str(M)] = dict(cell, **A.fit_eval(Xg[tr], yg[tr], Xg[te], yg[te], seed))
    return out


# The stream views (a second pass over the defended stream)
def defended(cfg, const, ch, rails, wnn_fn):
    """The pipeline's calibrate → defend of one chunk, {rail: array}, for a pressure or generic cfg tuple."""
    u = int(ch['sensor_id'])
    if len(cfg) == 4:                                  # pressure: (name, wnn, dT, dP)
        steps = {'temperature_C': cfg[2], 'pressure_Pa': cfg[3]}
    else:                                              # generic: (name, wnn, {rail: step} | None)
        steps = cfg[2] or {r: None for r in rails}
    return {r: A.wnn_qt(A.apply_calibration(ch[r], u, r, const), steps[r], wnn_fn, wnn=cfg[1]) for r in rails}


def psd_window(w, hann, fs, scale):
    """One-sided Welch-style density of one guarded-demeaned window (Hann, interior bins doubled)."""
    p = np.abs(np.fft.rfft(A.guarded_demean(w) * hann)) ** 2 * scale
    p[1:-1 if len(w) % 2 == 0 else None] *= 2
    return p


def reduce_psd(f, p, n=PSD_BANDS):
    """Mean PSD in n log-spaced bands over (f[1], f[-1]]: band centres (geometric) and means; empty bands dropped."""
    if len(f) - 1 <= n:
        return f[1:].tolist(), p[1:].tolist()
    edges = np.geomspace(f[1], f[-1], n + 1)
    which = np.clip(np.searchsorted(edges, f[1:], side='right') - 1, 0, n - 1)
    fc, pm = [], []
    for b in range(n):
        m = which == b
        if m.any():
            fc.append(float(np.sqrt(edges[b] * edges[b + 1])))
            pm.append(float(np.mean(p[1:][m])))
    return fc, pm


def pair_tolerance_ms(st):
    if st['kind'] == 'pressure':
        return float(PP.PAIR_TOL_MS)
    fs = PG.SPEC['fs']
    return 1000.0 * PG.SS / fs / 2 if PG.SPEC.get('paced') == 'chip' else max(1000.0, 2000.0 / fs)


def stream_views(st, cfg, const, fold):
    """Per unit and rail on the held-out fold: mean PSD, offset, noise floor, flat fraction; one aligned example
    window pair; the window grid (ws, ss, fs)."""
    rails, chunks = st['rails'], st['chunks']
    ws, ss = (PP.P.WS, PP.P.SS) if st['kind'] == 'pressure' else (PG.WS, PG.SS)
    fs = 5.0 if st['kind'] == 'pressure' else float(PG.SPEC['fs'])
    wnn_fn = PP.P.wavelet_notch_naive if st['kind'] == 'pressure' else PG.P.wavelet_notch_naive
    hann = get_window('hann', ws)
    scale = 1.0 / (fs * np.sum(hann ** 2))
    f = np.fft.rfftfreq(ws, d=1 / fs)
    acc = {r: {u: dict(psd=np.zeros(len(f)), n=0, s=0.0, s2=0.0, ns=0, d=0.0, d2=0.0, nd=0, flat=0)
               for u in (1, 2)} for r in rails}
    starts = {1: [], 2: []}
    for ci, ch in enumerate(chunks):
        if ch['label'] != fold:
            continue
        u = int(ch['sensor_id'])
        d = defended(cfg, const, ch, rails, wnn_fn)
        for r in rails:
            x = d[r]
            a = acc[r][u]
            a['s'] += float(np.sum(x)); a['s2'] += float(np.sum(x * x)); a['ns'] += len(x)
            dx = np.diff(x)
            a['d'] += float(np.sum(dx)); a['d2'] += float(np.sum(dx * dx)); a['nd'] += len(dx)
            for i in A.window_starts(len(x), ws, ss):
                w = x[i:i + ws]
                a['psd'] += psd_window(w, hann, fs, scale)
                a['n'] += 1
                a['flat'] += int(np.ptp(w) == 0)
        for i in A.window_starts(len(ch['ts']), ws, ss):
            starts[u].append((int(ch['ts'][i]), ci, i))
    out = dict(ws=ws, ss=ss, fs=fs, fold=fold, psd={}, offset={}, noise_floor={}, flat={}, n_windows={})
    for r in rails:
        fc = pm = None
        out['psd'][r] = {}
        for u in (1, 2):
            a = acc[r][u]
            if a['n']:
                fc, pm = reduce_psd(f, a['psd'] / a['n'])
                out['psd'][r][f'u{u}'] = pm
            else:
                out['psd'][r][f'u{u}'] = None
            out['offset'].setdefault(r, {})[f'u{u}'] = a['s'] / a['ns'] if a['ns'] else None
            var_d = a['d2'] / a['nd'] - (a['d'] / a['nd']) ** 2 if a['nd'] else None
            out['noise_floor'].setdefault(r, {})[f'u{u}'] = float(np.sqrt(max(var_d, 0.0)) / np.sqrt(2)) \
                if var_d is not None else None
            out['flat'].setdefault(r, {})[f'u{u}'] = a['flat'] / a['n'] if a['n'] else None
            out['n_windows'].setdefault(r, {})[f'u{u}'] = a['n']
        out['psd'][r]['f_hz'] = fc
        out['psd'][r]['f_cps'] = [x / fs for x in fc] if fc else None
    out['example'] = example_pair(st, cfg, const, starts, rails, ws, wnn_fn, fs)
    return out


def example_pair(st, cfg, const, starts, rails, ws, wnn_fn, fs):
    """The two units' windows at the test fold's median paired time, decimated to EXAMPLE_POINTS."""
    m1 = sorted(starts[1]); m2 = sorted(starts[2])
    if not m1 or not m2:
        return None
    t1 = np.array([t for t, _, _ in m1], float); t2 = np.array([t for t, _, _ in m2], float)
    i, j = C.align_nearest(t1, t2, pair_tolerance_ms(st))
    if not len(i):
        return None
    k = int(np.argmin(np.abs(t1[i] - np.median(t1[i]))))
    (t0, ci1, s1), (_, ci2, s2) = m1[i[k]], m2[j[k]]
    step = max(1, int(np.ceil(ws / EXAMPLE_POINTS)))
    out = dict(t0_ms=int(t0), t0_unit2_ms=int(t2[j[k]]), n_pairs=int(len(i)), decimation=step,
               t_s=(np.arange(0, ws, step) / fs).tolist(), index=np.arange(0, ws, step).tolist())
    for u, ci, s in ((1, ci1, s1), (2, ci2, s2)):
        d = defended(cfg, const, st['chunks'][ci], rails, wnn_fn)
        out[f'u{u}'] = {r: d[r][s:s + ws:step].tolist() for r in rails}
    return out


# One task: one config, one held-out fold
def set_gain(ckey):
    """The generic pipeline's calibration for this task, set explicitly both ways: a pool worker runs several tasks,
    so a gain task must not leave the gain constants behind for the next offset one."""
    gain = ckey == 'gain_train'
    PG.constants = G.constants if gain else G._offset_constants
    G.GAIN = gain


def constants_for(ckey, calib, fold):
    """The calibration constants the pipeline used for this task (None for `none`)."""
    if calib == 'none':
        return None
    if ST['kind'] == 'pressure':
        return PP.constants(calib, fold)
    set_gain(ckey)
    return PG.constants(calib, fold)


def build(ckey, cfg, calib, fold):
    """The pipeline's own stream: (X DataFrame, meta, const_info, utility, prefix map)."""
    fold_arg = fold if calib == 'train' else None
    if ST['kind'] == 'pressure':
        X, meta, utility, const_info = PP.build_stream(cfg, calib, fold_arg)
        prefix = dict(E.PRESSURE_LAYOUT['prefix'])
    else:
        set_gain(ckey)
        X, meta, flats, utility, const_info = PG.build_stream(cfg, calib, fold_arg)
        prefix = dict(PG.LAYOUT['prefix'])
    return X, meta, const_info, utility, prefix


def work(task):
    ckey, cfg, calib, calib_kind, fold, param = task
    t0 = time.time()
    seed = PG.P.SEED
    if ST['kind'] == 'generic':
        PG.SIGMA = param                                 # this fold's frozen σ (frozen_eval runs one pool per fold)
    X, meta, const_info, utility, prefix = build(ckey, cfg, calib, fold)
    cols = list(X.columns)
    cmap = column_map(cols, prefix)
    sub = subsets(cmap)
    y = meta.device.values
    te = (meta.session == fold).values
    tr = ~te
    Xa = X.values
    col_idx = {c: i for i, c in enumerate(cols)}

    def view(cs):
        return Xa[:, [col_idx[c] for c in cs]]
    prof = dict(model=ST['model'], eval=TAG['eval'], ckey=ckey, config=cfg[0], calib=calib, calib_kind=calib_kind,
                fold=fold, kind=ST['kind'], rails=list(ST['rails']), prefix=prefix, const=const_info,
                steps=({'temperature_C': cfg[2], 'pressure_Pa': cfg[3]} if ST['kind'] == 'pressure' else cfg[2]),
                paced='host' if ST['kind'] == 'pressure' else PG.SPEC.get('paced', 'host'),
                utility=utility, n_train=int(tr.sum()), n_test=int(te.sum()), n_features=len(cols), columns=cmap,
                bands=BANDS, families=FAMILIES + ['level'], **{k: v for k, v in TAG.items() if k != 'eval'})
    # the reproduction check first: shape / level / both per-window rows against the reference
    prof['featset'], prof['reproduces'] = {}, {}
    forests = {}
    for fs in FEATSETS:
        Xf = view(sub['featset'][fs])
        clf = fit(Xf[tr], y[tr], seed)
        forests[fs] = clf
        row = score(clf, Xf[te], y[te])
        ref = REF.get((ckey, fold, 'per_window', fs, 1))
        if ref is None or not same(row, ref):
            raise Mismatch(f"{ST['model']} {ckey} fold {fold} {fs}: {row['acc']}/{row['n_test']}/{row['n_correct']} "
                           f"against reference {None if ref is None else (ref['acc'], ref['n_test'], ref['n_correct'])}")
        prof['featset'][fs] = row
        prof['reproduces'][fs] = dict(acc=ref['acc'], n_test=ref['n_test'], n_correct=ref['n_correct'], ok=True)
    prof['by_rail'] = {r: {fs: fit_eval(view(cs)[tr], y[tr], view(cs)[te], y[te], seed) for fs, cs in d.items()}
                       for r, d in sub['by_rail'].items()}
    prof['by_family'] = {fam: fit_eval(view(cs)[tr], y[tr], view(cs)[te], y[te], seed)
                         for fam, cs in sub['by_family'].items()}
    prof['by_band'] = {b: fit_eval(view(cs)[tr], y[tr], view(cs)[te], y[te], seed) for b, cs in sub['by_band'].items()}
    both = sub['featset']['both']
    Xb = view(both)
    imp = importances(forests['both'], both, cmap, Xb[te], y[te], seed)
    prof['importance'] = imp
    prof['top'] = top_features(forests['both'], both, cmap, imp, Xb[tr], y[tr], Xb[te], y[te], seed)
    prof['consecutive'] = consecutive({fs: view(sub['featset'][fs]) for fs in FEATSETS}, meta, fold, seed)
    prof['persist_ref'] = {fs: {str(M): (None if skipped(REF.get((ckey, fold, 'persist', fs, M)))
                                         else float(REF[(ckey, fold, 'persist', fs, M)]['acc']))
                                for M in (16, 64, 128)} for fs in ('shape', 'both')}
    # per-window level histogram per rail (the L_mean column), then the stream views
    prof['level_hist'] = {r: per_unit_distribution(view([f'{prefix[r]}L_mean'])[te, 0], y[te]) for r in ST['rails']}
    const = constants_for(ckey, calib, fold)
    prof['views'] = stream_views(ST, cfg, const, fold)
    prof['seconds'] = round(time.time() - t0, 1)
    print(f"  done {ckey:11s} {fold:12s} both {prof['featset']['both']['acc']:.4f} reproduced, "
          f"{len(cols)} features, {prof['seconds']:.0f}s", flush=True)
    return prof


# Driver
def jsonable(x):
    """json.dump's `default`: numpy scalars and arrays as their Python values."""
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(f'{type(x).__name__} is not JSON serialisable')


def write_json(path, obj, **kw):
    """Write next to the target, then replace it: a run killed mid-write leaves no truncated file for a resume to skip."""
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, default=jsonable, **kw)
    os.replace(tmp, path)


def task_file(out_dir, ckey, fold):
    return os.path.join(out_dir, f'{ckey}__{fold}.json')


def run_pool(fn, tasks, out_dir, workers):
    """One JSON per finished task; the first failure cancels what has not started and is re-raised."""
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('fork')) as ex:
        futs = {ex.submit(fn, t): t for t in tasks}
        try:
            for fut in as_completed(futs):
                prof = fut.result()
                write_json(task_file(out_dir, prof['ckey'], prof['fold']), prof)
        except BaseException:
            for f in futs:
                f.cancel()
            raise


def run(eval_, model, workers=None, out_root=None):
    global ST, REF
    st = F.setup(eval_, model)
    st['model'] = model
    ST = st
    REF = {}
    record, tasks = {}, {}
    d = os.path.join(out_root or OUT, eval_, model)
    os.makedirs(d, exist_ok=True)
    for ckey, name, calib, calib_kind in configs_of(model):
        REF.update(reference_rows(eval_, model, ckey, name, calib))
    for fold in st['test']:
        param, record[fold] = F.fold_params(st, fold, False)
        for ckey, name, calib, calib_kind in configs_of(model):
            if name in F.SIGMA_FREE:
                cfg = [c for c in (PP.configs(st['pooled']) if st['kind'] == 'pressure' else PG.configs(None, [name]))
                       if c[0] == name][0]
            else:
                (cfg,) = F.fold_configs(st, param, [name])
            if not os.path.exists(task_file(d, ckey, fold)):
                tasks[(ckey, fold)] = (ckey, cfg, calib, calib_kind, fold, param)
    meta = dict(st['meta'], signature=dict(eval=eval_, configs=configs_of(model), folds=record, sigma_source='train',
                                           ws_source='pooled', top_n=TOP_N, perm_n=PERM_N, perm_repeats=PERM_REPEATS,
                                           m_consecutive=M_CONSEC, bands=BANDS))
    n_done = sum(1 for p in os.listdir(d) if p.endswith('.json') and p != '_meta.json')
    PP.check_resume(os.path.join(d, '_meta.json'), meta, n_done, RESUME_KEYS)      # existing profiles: the same input
    write_json(os.path.join(d, '_meta.json'), json.loads(json.dumps(meta, default=str)), indent=1)
    TAG.clear()
    TAG.update(eval=eval_, sigma_source='train', ws_source='pooled')
    print(f"{model} [{eval_}]: folds {st['test']}; {len(tasks)} tasks", flush=True)
    if tasks:
        run_pool(work, list(tasks.values()), d, min(workers or workers_of(model), len(tasks)))
    return d


# Reading the profiles back
def load_profiles(eval_, model, out_root=None):
    """{ckey: {fold: profile}} of one model and evaluation, and its meta (None when nothing has run)."""
    d = os.path.join(out_root or OUT, eval_, model)
    out, meta = {}, None
    if not os.path.isdir(d):
        return out, meta
    for p in sorted(os.listdir(d)):
        if p == '_meta.json':
            meta = json.load(open(os.path.join(d, p)))
        elif p.endswith('.json'):
            prof = json.load(open(os.path.join(d, p)))
            out.setdefault(prof['ckey'], {})[prof['fold']] = prof
    for folds in out.values():                        # profiles without `paced`: the meta has it
        for prof in folds.values():
            prof.setdefault('paced', (meta or {}).get('paced', 'host'))
    return out, meta


def models_done(eval_, out_root=None):
    d = os.path.join(out_root or OUT, eval_)
    return sorted(m for m in os.listdir(d) if os.path.isdir(os.path.join(d, m))) if os.path.isdir(d) else []


def mean_cell(cells):
    """The aggregate of per-fold fit_eval dicts: effective per fold then the mean, raw mean, the lowest
    per-class recall (inverted when the fold is below 50, summarize_swap.cell's rule) and whether any fold's forest
    collapsed onto one class; None if no fold has a cell."""
    cells = [c for c in cells if c and not c.get('skipped')]
    if not cells:
        return None
    recs = [min((c['rec0'], c['rec1']) if c['acc'] >= 0.5 else (1 - c['rec0'], 1 - c['rec1'])) for c in cells]
    return dict(eff=100 * float(np.mean([c['eff'] for c in cells])), raw=100 * float(np.mean([c['acc'] for c in cells])),
                rec_min=float(min(recs)), collapsed=any(r < COLLAPSE for r in recs), n=len(cells))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('eval', choices=EVALS)
    ap.add_argument('models', nargs='*')
    ap.add_argument('--workers', type=int)
    a = ap.parse_args(argv)
    PG.R.load_published('LPS22HB')
    PP.P = PG.P = PG.R.P
    S.check_swap_record()
    models = a.models or sorted(os.path.basename(p)[7:-6] for p in os.listdir(F.POOLED_OUT[a.eval])
                                if p.startswith('prelim_') and p.endswith('.jsonl') and p[7:-6] in
                                set(S.PRESSURE) | set(PG.MODELS))
    failed = []
    for m in models:
        try:
            run(a.eval, m, a.workers)
        except Exception as e:                         # the queue goes on; the model is named in the log
            failed.append(m)
            print(f'FAILED {m} [{a.eval}]: {type(e).__name__}: {e}', flush=True)
    return 1 if failed else 0


if __name__ == '__main__':  # pragma: no cover
    sys.exit(main())
