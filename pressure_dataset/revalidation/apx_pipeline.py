#!/usr/bin/env python3
"""
apx_pipeline.py: shared building blocks for anti-profiling evaluations

Used by the calibrated, no-adversary-side-demeaning experiment (`calibrated_pipeline.py`)
and by the multi-sensor evaluations. Every function is pure and takes the primitives it
needs (feature function, notch function, WS, SS) as arguments, so a script binds them to the
sweep module it evaluates and the control column stays exact.

How this differs from the pipeline of the sweeps in pressure_dataset/sweeps/:

* Static offsets are handled by the defence, not by the adversary. The sweep pipeline
  demeans every window on the adversary side, which removes the units' static offset
  (0.5–3 °C, 2–65 Pa) before classification. Here the defence carries a per-unit calibration
  constant (`offset_constants`, `quantile_linear_constants`, `session_start_constants`), the
  defended stream keeps its absolute level, and the adversary is given that level explicitly
  (`level_features`) in addition to the shape features.
* Flat windows are zeroed before demeaning (`guarded_demean`), so the dyadic-step rounding
  leak (see sweep_dT_fixed.py) does not exist in this pipeline.
* Effective accuracy and per-class recall are always returned together.
* The persistent observer (feature averaging over M scattered windows) is a first-class
  evaluation.

Nothing here reads files; loaders stay in the calling script.
"""
import math
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score

LEVEL_KEYS = ['mean', 'median', 'min', 'max', 'first', 'last', 'slope']


# Metrics
def effective(a):
    return max(a, 1.0 - a)


# Windows and features
def guarded_demean(w):
    """Demean a window; an exactly flat window is exactly zero (no rounding residue)."""
    return np.zeros_like(w) if np.ptp(w) == 0 else w - np.mean(w)


def level_features(w):
    """What adversary-side demeaning hides: the absolute level of the window."""
    return dict(mean=float(np.mean(w)), median=float(np.median(w)), min=float(np.min(w)),
                max=float(np.max(w)), first=float(w[0]), last=float(w[-1]),
                slope=float(w[-1] - w[0]))


def window_features(wt, wp, feat_fn, guard=True):
    """Shape features on the (guarded-)demeaned window for both channels, plus
    level features. Keys: t_<shape>, p_<shape>, tL_<level>, pL_<level>."""
    f = {}
    dt = guarded_demean(wt) if guard else wt - np.mean(wt)
    dp = guarded_demean(wp) if guard else wp - np.mean(wp)
    for k, v in feat_fn(dp).items():
        f[f'p_{k}'] = v
    for k, v in feat_fn(dt).items():
        f[f't_{k}'] = v
    for k, v in level_features(wt).items():
        f[f'tL_{k}'] = v
    for k, v in level_features(wp).items():
        f[f'pL_{k}'] = v
    return f


def feature_columns(cols):
    """Split a feature-name list into the three adversary views."""
    shape = [c for c in cols if c.startswith(('t_', 'p_'))]
    level = [c for c in cols if c.startswith(('tL_', 'pL_'))]
    return dict(shape=shape, level=level, both=shape + level)


def window_starts(n, WS, SS):
    """The sweeps' window rule (`range(0, n - WS, SS)`)."""
    return range(0, n - WS, SS)


# Defence
def wnn_qt(x, step, notch_fn, wnn=True):
    """The WNN+QT defence on one contiguous chunk: per-chunk demean → wavelet notch →
    re-add mean → quantise. `step=None` skips quantisation; `wnn=False` skips the notch."""
    y = np.asarray(x, dtype=float)
    if wnn:
        mu = np.mean(y)
        y = notch_fn(y - mu, 'db4', 4) + mu
    if step is not None:
        y = np.round(y / step) * step
    return y


# Calibration (the defence-side replacement for adversary-side demeaning)
def _unit_session_means(chunks, sessions, ch):
    """{session: {unit: sample-weighted mean of channel ch}}"""
    acc = {}
    for c in chunks:
        if c['label'] not in sessions:
            continue
        u = int(c['sensor_id'])
        n = len(c[ch])
        s, k = acc.setdefault(c['label'], {}).setdefault(u, [0.0, 0])
        acc[c['label']][u] = [s + float(np.sum(c[ch])), k + n]
    return {s: {u: v[0] / v[1] for u, v in d.items()} for s, d in acc.items()}


def offset_constants(chunks, train_sessions, channels=('temperature_C', 'pressure_Pa')):
    """One-time offset calibration against the pair midpoint, estimated on the training
    sessions only: per session d_s = mean(unit1) − mean(unit2); d = mean over sessions;
    unit 1 is corrected by −d/2, unit 2 by +d/2. Returns {ch: {1: (a, b), 2: (a, b)}} with
    calibrated = (x − a) / b (b = 1 here)."""
    out = {}
    for ch in channels:
        m = _unit_session_means(chunks, set(train_sessions), ch)
        ds = [m[s][1] - m[s][2] for s in m if 1 in m[s] and 2 in m[s]]
        d = float(np.mean(ds)) if ds else 0.0
        out[ch] = {1: (d / 2, 1.0), 2: (-d / 2, 1.0), 'd_sessions': ds}
    return out


def quantile_linear_constants(chunks, train_sessions, n_q=99, channels=('temperature_C', 'pressure_Pa')):
    """Offset + gain calibration without sample alignment: within each training session the
    two units see the same environment, so their sorted values pair by rank. For each session
    take n_q quantiles of each unit, reference = their midpoint, pool over sessions, fit
    unit ≈ a + b·reference by least squares. Returns {ch: {1: (a, b), 2: (a, b)}} with
    calibrated = (x − a) / b."""
    qs = np.linspace(0.01, 0.99, n_q)
    out = {}
    for ch in channels:
        per = {}
        for c in chunks:
            if c['label'] in set(train_sessions):
                per.setdefault(c['label'], {}).setdefault(int(c['sensor_id']), []).append(np.asarray(c[ch], float))
        Q1, Q2 = [], []
        for s, d in per.items():
            if 1 in d and 2 in d:
                Q1.append(np.quantile(np.concatenate(d[1]), qs))
                Q2.append(np.quantile(np.concatenate(d[2]), qs))
        if not Q1:
            out[ch] = {1: (0.0, 1.0), 2: (0.0, 1.0)}
            continue
        q1, q2 = np.concatenate(Q1), np.concatenate(Q2)
        ref = 0.5 * (q1 + q2)
        A = np.c_[np.ones_like(ref), ref]
        (a1, b1), *_ = np.linalg.lstsq(A, q1, rcond=None)
        (a2, b2), *_ = np.linalg.lstsq(A, q2, rcond=None)
        out[ch] = {1: (float(a1), float(b1)), 2: (float(a2), float(b2))}
    return out


def session_start_constants(chunks, session, n_samples, channels=('temperature_C', 'pressure_Pa')):
    """Per-deployment recalibration from the first n_samples of the session (first chunk of
    each unit). The caller must exclude those samples from evaluation."""
    out = {}
    first = {}
    for c in chunks:
        if c['label'] == session:
            first.setdefault(int(c['sensor_id']), c)   # chunks are stored in time order
    for ch in channels:
        if 1 in first and 2 in first:
            d = float(np.mean(first[1][ch][:n_samples]) - np.mean(first[2][ch][:n_samples]))
        else:
            d = 0.0
        out[ch] = {1: (d / 2, 1.0), 2: (-d / 2, 1.0)}
    return out


def apply_calibration(x, unit, ch, const):
    if const is None:
        return np.asarray(x, float)
    a, b = const[ch][int(unit)]
    return (np.asarray(x, float) - a) / b


# Adversaries
def rf(seed, n_jobs=1):
    return RandomForestClassifier(n_estimators=100, min_samples_leaf=2, random_state=seed, n_jobs=n_jobs)


def fit_eval(X_tr, y_tr, X_te, y_te, seed, n_jobs=1):
    clf = rf(seed, n_jobs).fit(X_tr, y_tr)
    pred = clf.predict(X_te)
    acc = float(accuracy_score(y_te, pred))
    rec = recall_score(y_te, pred, average=None, labels=[0, 1], zero_division=0)
    return dict(acc=acc, eff=effective(acc), rec0=float(rec[0]), rec1=float(rec[1]),
                n_test=int(len(y_te)), n_correct=int((pred == y_te).sum()))


def summarize_folds(rows):
    """Aggregate per-fold dicts from fit_eval: mean/std of acc and eff, pooled acc with a
    95 % binomial half-width (folds are independent sessions)."""
    accs = np.array([r['acc'] for r in rows])
    n = sum(r['n_test'] for r in rows); k = sum(r['n_correct'] for r in rows)
    pooled = k / n if n else float('nan')
    return dict(acc_mean=float(accs.mean()), acc_std=float(accs.std(ddof=1)) if len(accs) > 1 else 0.0,
                eff_mean=float(np.mean([effective(a) for a in accs])),
                rec0_mean=float(np.mean([r['rec0'] for r in rows])),
                rec1_mean=float(np.mean([r['rec1'] for r in rows])),
                acc_pooled=float(pooled),
                ci95_halfwidth=float(1.96 * math.sqrt(pooled * (1 - pooled) / n)) if n else float('nan'),
                n_folds=len(rows), n_test_total=int(n))


def random_group_average(X, meta, M, rng):
    """Persistent observer: average feature vectors over M windows drawn at random within
    each (chunk, device) — no contiguous time, so a gain with M is accumulation of the
    per-window residual, not drift tracking. meta: DataFrame with chunk, device, session."""
    Xs, ys, gs = [], [], []
    for (ci, dev, ses), sub in meta.groupby(['chunk', 'device', 'session']):
        idx = sub.index.values
        if len(idx) < M:
            continue
        perm = rng.permutation(len(idx))
        for i in range(0, len(idx) - M + 1, M):
            Xs.append(X[idx[perm[i:i + M]]].mean(axis=0)); ys.append(dev); gs.append(ses)
    return np.array(Xs), np.array(ys), np.array(gs)


def paired_level_diagnostic(lv1, lv2):
    """The simultaneous-comparison adversary: windows of the two co-located units aligned by
    index within a session; who is higher? Returns the fraction of pairs at an identical
    level (indistinguishable), and the effective accuracy of an adversary who knows the
    persistent sign (ties count 1/2)."""
    n = min(len(lv1), len(lv2))
    if n == 0:
        return dict(n_pairs=0, frac_equal=float('nan'), paired_eff=float('nan'))
    a, b = np.asarray(lv1[:n]), np.asarray(lv2[:n])
    eq = float(np.mean(a == b)); gt = float(np.mean(a > b)); lt = float(np.mean(a < b))
    return dict(n_pairs=int(n), frac_equal=eq, paired_eff=0.5 * eq + max(gt, lt),
                frac_unit1_higher=gt)
