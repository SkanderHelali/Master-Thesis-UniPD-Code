#!/usr/bin/env python3
"""
campaign_eval.py: the model-agnostic pieces for evaluating the multi-sensor dataset's modalities

`apx_pipeline.py` is written for two channels (temperature, pressure) at 5 Hz. The multi-sensor rig
logs 18 models with one to five channels at 0.5–125 Hz. Three generalisations, nothing more:

* `bind_features(module, ws, fs)`: the extractor `win_feats_opt` (and the helpers it
  calls) re-bound to a window length and a sample rate. The two module constants that depend on
  them, `HANN_WINDOW` and `PEAK_FREQ_LOOKUP`, are the only change; the code objects are the
  original ones, not a copy (no re-typed extractors). With ws = 256, fs = 5 it
  returns exactly what the original function does.
* `window_features_multi(...)`: `apx_pipeline.window_features` for any set of channels. With the
  pressure prefixes and order (`PRESSURE_LAYOUT`) its output equals `window_features` key for key
  and in the same order, so a run through this path reproduces the pressure pipeline exactly.
* `views(cols, prefixes)`: the shape / level / both column split for any prefixes.

`timing_windows(...)` describes a unit's sampling clock per wall-clock window, for the rate-only
control of the chip-paced models.

`window_length(fs)` is the preliminary window rule: at least the pressure dataset's 256 samples and at
least its 51.2 s (256 samples at 5 Hz), whichever is longer.
"""
import types

import numpy as np
import pandas as pd
from scipy.signal import get_window

PUBLISHED_FUNCS = ('fast_psd', 'fast_entropy_opt', 'hjorth_opt', 'fast_corr_1_opt', 'fast_corr_2_opt', 'win_feats_opt')
PRESSURE_LAYOUT = dict(shape_order=['pressure_Pa', 'temperature_C'], level_order=['temperature_C', 'pressure_Pa'],
                       prefix={'pressure_Pa': 'p', 'temperature_C': 't'})


def window_length(fs, min_samples=256, min_seconds=51.2):
    return max(min_samples, int(round(min_seconds * fs)))


def bind_features(module, ws, fs):
    """win_feats_opt with HANN_WINDOW and PEAK_FREQ_LOOKUP set for (ws, fs)."""
    g = dict(vars(module))
    g['HANN_WINDOW'] = get_window('hann', ws)
    g['PEAK_FREQ_LOOKUP'] = np.fft.rfftfreq(ws, d=1 / fs)
    for name in PUBLISHED_FUNCS:
        f = getattr(module, name)
        g[name] = types.FunctionType(f.__code__, g, name, f.__defaults__, f.__closure__)
    return g['win_feats_opt']


def layout(rails):
    """Shape and level in rail order, each rail its own prefix."""
    return dict(shape_order=list(rails), level_order=list(rails), prefix={r: r for r in rails})


def window_features_multi(windows, feat_fn, demean_fn, level_fn, shape_order, level_order, prefix):
    """Shape features of the demeaned window per channel (`<prefix>_<feature>`), then level
    features per channel (`<prefix>L_<key>`)."""
    f = {}
    for ch in shape_order:
        for k, v in feat_fn(demean_fn(windows[ch])).items():
            f[f'{prefix[ch]}_{k}'] = v
    for ch in level_order:
        for k, v in level_fn(windows[ch]).items():
            f[f'{prefix[ch]}L_{k}'] = v
    return f


def views(cols, prefixes):
    level = [c for c in cols if any(c.startswith(p + 'L_') for p in prefixes)]
    lv = set(level)
    shape = [c for c in cols if c not in lv]
    return dict(shape=shape, level=level, both=shape + level)


def timing_windows(ts_ms, mono_ns, win_ms, min_samples=3, origin_ms=None):
    """Per wall-clock window of `win_ms` on a grid from `origin_ms` (default: the first time stamp;
    give both units the same origin so their windows coincide): its start, the sample count, the
    rate (samples per second of the window), and the median and IQR of the steps in ms taken from the
    monotonic clock. Windows with fewer than `min_samples` samples are left out. `ts_ms` sorted."""
    ts_ms = np.asarray(ts_ms, dtype=np.int64)
    mono_ns = np.asarray(mono_ns, dtype=np.int64)
    if not len(ts_ms):
        return pd.DataFrame(columns=['start_ms', 'n', 'rate_hz', 'step_med_ms', 'step_iqr_ms'])
    origin = int(ts_ms[0]) if origin_ms is None else int(origin_ms)
    b = (ts_ms - origin) // win_ms
    cut = np.flatnonzero(np.diff(b)) + 1
    rows = []
    for k, m in zip(b[np.r_[0, cut]], np.split(mono_ns, cut)):
        if len(m) < min_samples:
            continue
        d = np.diff(m) / 1e6
        q75, q25 = np.percentile(d, [75, 25])
        rows.append((int(origin + k * win_ms), len(m), 1000.0 * len(m) / win_ms, float(np.median(d)), float(q75 - q25)))
    return pd.DataFrame(rows, columns=['start_ms', 'n', 'rate_hz', 'step_med_ms', 'step_iqr_ms'])
