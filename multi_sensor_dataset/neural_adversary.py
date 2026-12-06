#!/usr/bin/env python3
"""
neural_adversary.py: a convolutional and a residual network on the pipeline's own windows

Every number of the multi-sensor dataset is a random forest on 23 + 7 hand features per rail. This is the control
on that adversary: the two networks of the pressure dataset (`pressure_dataset/six_config/train_adversary_hybrid.py`:
SensorCNN, ResNet1D) trained on the raw windows the forest's features were computed from, on the calibrated unfiltered
stream (`clean`, calibration `train`) and under the fixed defence (pressure hyb_0.35, the others hyb_k16; the
offset + gain stream of gain_calib for VEML7700, LTR390, AGS02MA). One question per model: does a network on the
same windows read more than the forest?

What is held fixed, so a row is comparable with frozen/<EVAL>/prelim_<MODEL>.jsonl:
* the streams: `frozen_eval.setup` / `fold_params` / `fold_configs`, built by `signature_profile.build` (it knows
  the gain twin), step frozen on the fold's training data;
* the windows: the pipeline's own. Its builders return features only, so this process wraps the two functions
  they hand each window to (`campaign_eval.window_features_multi`, `apx_pipeline.window_features`) and records
  the window on the way through. No existing file is edited and no existing row can move;
* the identity check: the per-window forest is refitted on the builder's feature matrix and its rows (shape, level,
  both) must equal the reference rows (`acc`, `n_test`, `n_correct`), or the task is refused (`Mismatch`). The
  recorded windows are then the forest's windows by construction.

What the network sees (two views, mirroring the forest's `shape` and `both`):
* shape: per rail, the window with its mean removed by `apx_pipeline.guarded_demean` (an exactly constant window is
  exactly zero), divided by a scale that does not depend on the window: the fold's frozen step on a defended
  stream, the training noise floor σ on the unfiltered one;
* both: the shape channels plus one level channel per rail, the window's mean standardised with the fit windows'
  statistics and clipped to their range, repeated along the window.
A rail that is constant over the whole fit set is zeros. On the unfiltered pressure streams only the shape view is
read: their calibration constants are not rounded to the lattice, and the level would read the constant's fraction.

Selection and scoring (fixed before the first run):
* validation = the last 15 % of each training session by wall-clock time, the same cut for both units; the fit
  windows that share a sample with a validation window are dropped. Never the test session;
* a fixed number of updates per training (identity training sets run from 1,300 to 31,600 windows), Adam 1e-3,
  weight decay 1e-4, cosine schedule, batch 64, as in the pressure dataset's revalidation. The state is chosen on
  validation LOSS; the last state's test accuracy is reported beside it;
* the forest is refitted on the same fit windows (`net: forest`), and the network is compared with that row;
* three seeds; per fold and seed: raw accuracy, both recalls, effective accuracy, the collapse flag, the vote over
  the per-window predictions at M = 16 and 64 on the vote observer's groups.

Two stages, so no process is forked after the GPU is initialised: the streams are built in a pool (window cache
under neural/cache/, ignored by git), then the trainings run one at a time.

Usage:  python neural_adversary.py EVAL MODEL [--streams clean,defended] [--views shape,both] [--nets cnn,resnet]
            [--seeds 3] [--folds a,b] [--updates N] [--every N] [--workers N] [--control shuffled|blind] [--keep-cache]
            [--build-only] [--gates neural/gate_table_phase<N>.tsv] [--out DIR]
        python neural_adversary.py EVAL MODEL --report
Output: neural/<EVAL>/nn_<MODEL>.jsonl, neural/<EVAL>/nn_<MODEL>_meta.json
"""
import os
import io
import csv
import sys
import json
import time
import shutil
import hashlib
import zipfile
import argparse
import contextlib
import importlib.util

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import frozen_eval as F                      # noqa: E402
import vote_observer as V                    # noqa: E402
import signature_profile as SP               # noqa: E402

PG, PP, S, A, E = F.PG, F.PP, F.S, F.PG.A, F.E
MAY28 = os.path.join(os.path.dirname(HERE), 'pressure_dataset', 'six_config', 'train_adversary_hybrid.py')
EVALS = ['identity', 'primary', 'primary04']
OUT = os.path.join(HERE, 'neural')
CALIB = 'train'
NETS = ['cnn', 'resnet']
VIEWS = ['shape', 'both']
FEATSETS = ['shape', 'level', 'both']
N_SEEDS = 3
UPDATES, EVERY, BATCH = 6000, 300, 64        # ≈ 30 epochs of ≈ 200 batches
LR, WEIGHT_DECAY = 1e-3, 1e-4
VAL_FRAC = 0.15
M_VOTE = [16, 64]
COLLAPSE = SP.COLLAPSE
POWER_GAP = 0.05                             # the power gate: the network within this of the forest, unfiltered,
POWER_FLOOR = 0.56                           # and itself above the thesis's band
SWAPPED = ['primary', 'primary04']           # the test session is after the position swap: raw accuracy has a side
GATE_STATUS = ('gated', 'no power', 'refused')   # what a written gate table can say of a cell (neural_gates.py)
TRAIN_ACC_N = 2048
HEAVY = ['TMAG5273', 'MSA311', 'LIS3DH']     # long windows: fewer builders at once
SETTINGS = ('updates', 'every', 'batch', 'lr', 'weight_decay', 'val_frac', 'm_vote')   # a resume must not mix these
INPUT_KEYS = ('n_chunks', 'n_calib_chunks', 'noise_floor')     # the loader's record of its input (the noise floor is
                                                               # computed from every value: the proxy for the data itself)

# set before the build pool is forked, inherited by the workers
ST = None
REF = {}
CACHE = None
TAG = {}
DONE = set()                                 # the keys already in the output: a rebuilt stream does not repeat them
_M28 = None


class Mismatch(RuntimeError):
    """The refitted per-window forest differs from the reference row: the windows are not the frozen pipeline's."""


# Streams
def streams_of(model):
    """{stream: dict(ckey, config)}: `ckey` is signature_profile's (it picks the calibration and the reference file)."""
    fixed = SP.FIXED[SP.kind(model)]
    return {'clean': dict(ckey='clean_none', config='clean'),
            'defended': dict(ckey='gain_train' if model in SP.GAIN_MODELS else 'hyb_train', config=fixed)}


def views_of(stream, kind):
    """The unfiltered pressure streams are read in the shape view only (their constants are off the lattice)."""
    return ['shape'] if (stream == 'clean' and kind == 'pressure') else list(VIEWS)


def stream_cfg(st, config, param):
    """The pipeline's config tuple of one stream for one fold (signature_profile.run's rule)."""
    if config in F.SIGMA_FREE:
        cfgs = PP.configs(st['pooled']) if st['kind'] == 'pressure' else PG.configs(None, [config])
        return [c for c in cfgs if c[0] == config][0]
    (cfg,) = F.fold_configs(st, param, [config])
    return cfg


def scales(st, cfg, param, fold):
    """{rail: the divisor of its shape channel}: the frozen step where the stream is quantized, else the noise floor
    σ of the fold's training data; 1 where neither exists (a rail that never moves)."""
    rails = st['rails']
    steps = dict(temperature_C=cfg[2], pressure_Pa=cfg[3]) if st['kind'] == 'pressure' else (cfg[2] or {})
    if all(steps.get(r) for r in rails):
        return {r: float(steps[r]) for r in rails}
    sigma = F.sigma_of(F.training(st['chunks'], fold), rails) if st['kind'] == 'pressure' else param
    return {r: float(steps.get(r) or sigma.get(r) or 1.0) for r in rails}


def window_grid(st):
    return (PP.P.WS, PP.P.SS) if st['kind'] == 'pressure' else (PG.WS, PG.SS)


def n_windows(st):
    ws, ss = window_grid(st)
    return sum(len(A.window_starts(len(c[st['rails'][0]]), ws, ss)) for c in st['chunks'])


# The recorder
class Recorder:
    """Takes each window as the pipeline cuts it: the guarded-demeaned window over the rail's scale (float32, into
    `shape`, which may be a memory map), its mean and whether it is exactly flat."""

    def __init__(self, rails, scale, shape):
        self.rails, self.scale, self.shape = list(rails), dict(scale), shape
        self.level = np.zeros(shape.shape[:2])
        self.flat = np.zeros(shape.shape[:2], bool)
        self.n = 0

    def add(self, windows):
        for k, r in enumerate(self.rails):
            w = np.asarray(windows[r], float)
            self.shape[self.n, k] = A.guarded_demean(w) / self.scale[r]
            self.level[self.n, k] = np.mean(w)
            self.flat[self.n, k] = np.ptp(w) == 0
        self.n += 1


@contextlib.contextmanager
def recording(rec):
    """While open, the two functions the builders hand their windows to also hand them to `rec`."""
    multi, single = E.window_features_multi, A.window_features

    def multi_(windows, *a, **k):
        rec.add(windows)
        return multi(windows, *a, **k)

    def single_(wt, wp, *a, **k):
        rec.add(dict(temperature_C=wt, pressure_Pa=wp))
        return single(wt, wp, *a, **k)
    E.window_features_multi, A.window_features = multi_, single_
    try:
        yield rec
    finally:
        E.window_features_multi, A.window_features = multi, single


# Fit / validation / test
def split(meta, fold, ws, ss, frac=VAL_FRAC):
    """(fit, val, test) masks over the builder's windows. Validation is the last `frac` of each training session by
    wall-clock time (one cut per session, so both units lose the same hours). Windows j and j + k of a chunk share
    samples while k·ss < ws; the fit windows that close to a validation window of their chunk are dropped."""
    t0, ses, chunk, idx = meta.t0.values, meta.session.values, meta.chunk.values, meta.idx.values
    test = ses == fold
    val = np.zeros(len(meta), bool)
    for s in pd.unique(ses[~test]):
        m = ses == s
        lo, hi = t0[m].min(), t0[m].max()
        val |= m & (t0 >= lo + (1 - frac) * (hi - lo))
    fit = ~test & ~val
    for c in np.unique(chunk[val]):
        m = chunk == c
        first = idx[m & val].min()
        fit &= ~(m & ((first - idx) * ss < ws) & (idx < first))
    return fit, val, test


def shares_samples(meta, a, b, ws, ss):
    """True if a window of mask `a` and one of mask `b` in the same chunk share a sample."""
    for c in np.intersect1d(meta.chunk.values[a], meta.chunk.values[b]):
        m = meta.chunk.values == c
        ia, ib = meta.idx.values[m & a], meta.idx.values[m & b]
        if (np.abs(ia[:, None] - ib[None, :]) * ss < ws).any():
            return True
    return False


# Scoring
def collapsed(r):
    """summarize_swap's rule: the lowest recall of the adversary that inverts a consistently wrong classifier."""
    recs = (r['rec0'], r['rec1']) if r['acc'] >= 0.5 else (1 - r['rec0'], 1 - r['rec1'])
    return bool(min(recs) < COLLAPSE)


def majority_share(y):
    return float(max(np.mean(y), 1 - np.mean(y)))


def cell(pred, y, prefix=''):
    r = V.score(pred, y)
    r['collapsed'] = collapsed(r)
    return {prefix + k: v for k, v in r.items()}


def votes(pred, proba, meta, fold, config):
    """{vote_major_<M>, vote_prob_<M>, vote_n_<M>}: the vote observer's groups over these per-window predictions;
    None where the persist rule gives no row (fewer than MIN_GROUPS groups, or one unit only)."""
    out = {}
    for M in M_VOTE:
        groups = V.random_groups(meta, M, V.persist_rng(M, config, CALIB, PG.P.SEED))
        maj, prb, yg, _ = V.vote(pred, proba, groups, fold)
        ok = len(yg) >= V.MIN_GROUPS and len(np.unique(yg)) == 2
        out[f'vote_major_{M}'] = float(np.mean(maj == yg)) if ok else None
        out[f'vote_prob_{M}'] = float(np.mean(prb == yg)) if ok else None
        out[f'vote_n_{M}'] = int(len(yg))
    return out


def windows_ok(shape, flat, block=2048):
    """Every recorded value finite, and every window the pipeline would call flat exactly zero (block by block:
    `shape` may be a memory map of a few GB)."""
    for i in range(0, len(shape), block):
        part = np.asarray(shape[i:i + block])
        if not np.isfinite(part).all() or part[flat[i:i + block]].any():
            return False
    return True


def full(n, test, values, fill):
    out = np.full(n, fill)
    out[test] = values
    return out


# Stage 1: one stream, one fold (a forked worker)
def cache_paths(stream, fold):
    base = os.path.join(CACHE, f'{stream}__{fold}')
    return base + '_shape.npy', base + '_meta.npz'


def stamp_of(st, record, cfg):
    """What a window cache was built from: the loader's record of its input, the fold's frozen parameters, the config."""
    blob = json.dumps([{k: st['meta'].get(k) for k in INPUT_KEYS}, record, cfg], sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()


def cache_ok(stream, fold, stamp):
    """Both cache files are there and were built from this input (a half-written or foreign cache is not trusted)."""
    shape_path, meta_path = cache_paths(stream, fold)
    try:
        return os.path.exists(shape_path) and str(np.load(meta_path)['stamp']) == stamp
    except (OSError, ValueError, KeyError, zipfile.BadZipFile):
        return False


def check_resume(meta_path, meta, n_done):
    """Rows already written must come from this input, these frozen parameters and these settings, or the run is
    refused. Returns the fold records of the earlier runs, which the new meta keeps."""
    if not n_done:
        return {}
    old = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    new = json.loads(json.dumps(meta, default=str))
    was, now = old.get('neural', {}), new['neural']
    bad = [k for k in SETTINGS if was.get(k) != now[k]] + [k for k in INPUT_KEYS if old.get(k) != new.get(k)] \
        + [f'fold {f}' for f in now['folds'] if f in was.get('folds', {}) and was['folds'][f] != now['folds'][f]]
    if bad:
        raise SystemExit(f'{meta_path}: {n_done} rows exist, written with another {", ".join(bad)}. Refused.')
    return was.get('folds', {})


def key(net, stream, view, seed, fold, control=None):
    return '|'.join(str(x) for x in (control or 'none', stream, view, net, seed, fold))


def forest_rows(X, prefix, meta, fit, val, test, base, stream, fold, config):
    """The identity check (full training set, against the reference rows), then the comparator: the same forest
    fitted on the fit windows only, scored on validation and test, with its votes."""
    y = meta.device.values
    seed = PG.P.SEED
    rows = []
    for fs, cols in E.views(list(X.columns), list(prefix.values())).items():
        Xv = X[cols].values
        got = A.fit_eval(Xv[~test], y[~test], Xv[test], y[test], seed)
        ref = REF.get((base['ckey'], fold, 'per_window', fs, 1))
        if ref is None or not V.same(got, ref):
            raise Mismatch(f"{base['model']} {stream} fold {fold} {fs}: {got['acc']}/{got['n_test']}/{got['n_correct']} "
                           f"against reference {None if ref is None else (ref['acc'], ref['n_test'], ref['n_correct'])}")
        clf = A.rf(seed).fit(Xv[fit], y[fit])
        pred = clf.predict(Xv[test])
        proba = clf.predict_proba(Xv[test])[:, list(clf.classes_).index(1)]
        n = len(y)
        rows.append(dict(base, net='forest', view=fs, seed=seed, key=key('forest', stream, fs, seed, fold),
                         reproduces=True, full_acc=got['acc'], **cell(pred, y[test]),
                         val_acc=float(np.mean(clf.predict(Xv[val]) == y[val])),
                         **votes(full(n, test, pred, -1), full(n, test, proba, np.nan), meta, fold, config)))
    return rows


def build_task(task):
    """Build one stream for one fold with the recorder on, check it, write the window cache, return the forest rows."""
    stream, ckey, cfg, fold, param, stamp = task
    t_start = time.time()
    st = ST
    if st['kind'] == 'generic':
        PG.SIGMA = param                                 # this fold's frozen σ, as signature_profile.work sets it
    ws, ss = window_grid(st)
    scale = scales(st, cfg, param, fold)
    shape_path, meta_path = cache_paths(stream, fold)
    tmp = shape_path + '.tmp'
    shape = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.float32, shape=(n_windows(st), len(st['rails']), ws))
    rec = Recorder(st['rails'], scale, shape)
    with recording(rec):
        X, meta, const_info, utility, prefix = SP.build(ckey, cfg, CALIB, fold)
    if rec.n != len(meta) or rec.n != len(shape):
        raise Mismatch(f"{st['model']} {stream} fold {fold}: {rec.n} windows recorded, {len(meta)} built, {len(shape)} expected")
    for k, r in enumerate(st['rails']):                  # the builder's own level feature is this window's mean
        if not np.array_equal(rec.level[:, k], X[f'{prefix[r]}L_mean'].values):
            raise Mismatch(f"{st['model']} {stream} fold {fold}: the recorded windows are not in the builder's row order ({r})")
    if not windows_ok(shape, rec.flat):
        raise Mismatch(f"{st['model']} {stream} fold {fold}: a window is not finite, or a flat window is not zero")
    fit, val, test = split(meta, fold, ws, ss)
    if shares_samples(meta, fit, val, ws, ss) or not (fit.any() and val.any() and test.any()):
        raise Mismatch(f"{st['model']} {stream} fold {fold}: the fit and validation windows overlap, or a part is empty")
    y = meta.device.values
    base = dict(model=st['model'], stream=stream, ckey=ckey, config=cfg[0], calib=CALIB, fold=fold, control=None,
                ws=int(ws), n_rails=len(st['rails']), n_fit=int(fit.sum()), n_val=int(val.sum()),
                chance=majority_share(y[test]), scale=scale, const=json.dumps(const_info), **utility, **TAG)
    rows = forest_rows(X, prefix, meta, fit, val, test, base, stream, fold, cfg[0])
    shape.flush()
    del shape
    np.savez(meta_path + '.tmp.npz', level=rec.level, flat=rec.flat, y=y.astype(np.int64), fit=fit, val=val, test=test,
             chunk=meta.chunk.values, idx=meta.idx.values, t0=meta.t0.values, session=meta.session.values.astype(str),
             base=json.dumps(base), stamp=stamp)
    os.replace(tmp, shape_path)
    os.replace(meta_path + '.tmp.npz', meta_path)
    print(f"  built {stream}|{fold}: {rec.n} windows × {len(st['rails'])} rails × {ws}, fit {base['n_fit']} / val "
          f"{base['n_val']} / test {int(test.sum())}, forest reproduced [{time.time() - t_start:.0f}s]", flush=True)
    return [r for r in rows if r['key'] not in DONE]


# The networks
def published():
    """The pressure dataset's training script as a module (SensorCNN, ResNet1D): that script's classes, not a copy."""
    global _M28
    if _M28 is None:
        spec = importlib.util.spec_from_file_location('published_28may', MAY28)
        mod = importlib.util.module_from_spec(spec)
        with contextlib.redirect_stdout(io.StringIO()):
            spec.loader.exec_module(mod)
        _M28 = mod
    return _M28


def make_net(kind, n_ch):
    """That script's network with the changes this data forces: the first convolution takes `n_ch` channels;
    SensorCNN's last pooling is followed by an adaptive average to the 32 positions its linear layer assumes (the
    identity on 256 samples). ResNet1D ends in global pooling and is otherwise untouched."""
    import torch.nn as nn
    M = published()
    if kind == 'cnn':
        net = M.SensorCNN()
        net.conv1 = nn.Conv1d(n_ch, 16, kernel_size=7, stride=1, padding=3)
        net.pool3 = nn.Sequential(nn.MaxPool1d(2), nn.AdaptiveAvgPool1d(32))
        return net
    if kind == 'resnet':
        net = M.ResNet1D()
        net.init_conv[0] = nn.Conv1d(n_ch, 16, 7, 1, 3, bias=False)
        return net
    raise ValueError(f'unknown network {kind!r}')


# Stage 2: the tensors of one stream and fold, and one training
def level_channels(level, fit):
    """One level per rail and window: the window mean, clipped to the fit windows' range and standardised with their
    mean and deviation; zeros for a rail whose level never moves in the fit set."""
    tr = level[fit]
    lo, hi, mu, sd = tr.min(0), tr.max(0), tr.mean(0), tr.std(0)
    z = (np.clip(level, lo, hi) - mu) / np.where(sd > 0, sd, 1.0)
    z[:, sd == 0] = 0.0
    return z.astype(np.float32)


def load_cache(stream, fold):
    """dict(shape, z, alive: torch tensors; y, fit, val, test: arrays; meta: the builder's frame; base)."""
    import torch
    shape_path, meta_path = cache_paths(stream, fold)
    m = np.load(meta_path)
    meta = pd.DataFrame(dict(chunk=m['chunk'], device=m['y'], session=m['session'], idx=m['idx'], t0=m['t0']))
    alive = ~m['flat'][m['fit']].all(axis=0)             # a rail flat in every fit window is zeros everywhere
    return dict(shape=torch.from_numpy(np.load(shape_path)), z=torch.from_numpy(level_channels(m['level'], m['fit'])),
                alive=torch.from_numpy(alive.astype(np.float32))[None, :, None], y=m['y'], fit=m['fit'], val=m['val'],
                test=m['test'], meta=meta, base=json.loads(str(m['base'])))


def batch(d, idx, view, device):
    import torch
    x = d['shape'][idx] * d['alive']
    if view == 'both':
        x = torch.cat([x, d['z'][idx].unsqueeze(2).expand(-1, -1, x.shape[2])], dim=1)
    return x.to(device)


def n_channels(d, view):
    return d['shape'].shape[1] * (2 if view == 'both' else 1)


def predict(net, d, idx, view, device, bs=256):
    """Logits of the windows `idx` (evaluation mode, no gradient)."""
    import torch
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            out.append(net(batch(d, idx[i:i + bs], view, device)).squeeze(1).float().cpu())
    return torch.cat(out).numpy()


def bce(logits, y):
    """Mean binary cross-entropy from logits (BCEWithLogitsLoss, in numpy)."""
    return float(np.mean(np.logaddexp(0.0, -(2.0 * y - 1.0) * logits)))


def checkpoints(updates, every):
    """The updates after which validation is read: every `every`, three earlier ones, and the last."""
    early = {max(1, every // 6), max(1, every // 3), max(1, 2 * every // 3)}
    return sorted({u for u in early | set(range(every, updates + 1, every)) | {updates} if u <= updates})


def train_one(kind, view, d, seed, device, updates=UPDATES, every=EVERY, bs=BATCH, shuffled=False, blind=False):
    """Train one network; returns dict(logits at the state of lowest validation loss and at the last state, both on
    the test windows; the validation curve; accuracies on validation and on a sample of the fit windows)."""
    import torch
    import torch.nn as nn
    y = d['y'].astype(np.float32)
    fit_idx, val_idx, test_idx = (np.flatnonzero(d[k]) for k in ('fit', 'val', 'test'))
    if len(fit_idx) < 2:
        raise ValueError('fewer than two fit windows')
    y_fit, y_val = y.copy(), y[val_idx]
    if shuffled or blind:                                # the controls: labels that carry nothing
        rs = np.random.RandomState(seed)
        y_fit[fit_idx] = rs.permutation(y[fit_idx])
        if blind:                                        # ... and none to choose the state by: on a model whose units
            y_val = rs.permutation(y_val)                # any function of the input splits, the choice alone aligns one
    torch.manual_seed(seed)
    net = make_net(kind, n_channels(d, view)).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=updates)
    crit = nn.BCEWithLogitsLoss()
    gen = torch.Generator().manual_seed(seed)
    bs = min(bs, len(fit_idx))
    yt = torch.from_numpy(y_fit)
    at, curve, best, u, t_start = set(checkpoints(updates, every)), [], None, 0, time.time()
    while u < updates:
        perm = fit_idx[torch.randperm(len(fit_idx), generator=gen).numpy()]
        for i in range(0, len(perm) - bs + 1, bs):       # full batches only: the networks carry batch norm
            sel = perm[i:i + bs]
            net.train()
            opt.zero_grad()
            loss = crit(net(batch(d, sel, view, device)).squeeze(1), yt[sel].to(device))
            loss.backward()
            opt.step()
            sched.step()
            u += 1
            if u in at:
                lv = predict(net, d, val_idx, view, device)
                vl, va = bce(lv, y_val), float(np.mean((lv > 0) == (y_val > 0.5)))
                curve.append((u, round(vl, 5), round(va, 5)))
                if best is None or vl < best[1]:
                    best = (u, vl, va, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
            if u >= updates:
                break
    last = predict(net, d, test_idx, view, device)
    net.load_state_dict(best[3])
    sub = fit_idx[np.random.RandomState(seed).permutation(len(fit_idx))[:TRAIN_ACC_N]]
    return dict(logits=predict(net, d, test_idx, view, device), last=last, curve=curve, best_update=best[0],
                val_loss=best[1], val_acc=best[2],
                train_acc=float(np.mean((predict(net, d, sub, view, device) > 0) == (y_fit[sub] > 0.5))),
                seconds=time.time() - t_start, updates=updates, batch=bs)


def nn_row(d, kind, view, seed, device, updates, every, control):
    """One result row: the selected state scored on the test session, the last state beside it, the votes."""
    r = train_one(kind, view, d, seed, device, updates, every, shuffled=control == 'shuffled', blind=control == 'blind')
    base, test, y, fold = d['base'], d['test'], d['y'], d['base']['fold']
    logits, last = r.pop('logits'), r.pop('last')
    pred = (logits > 0).astype(int)
    proba = np.exp(-np.logaddexp(0.0, -logits))          # the sigmoid, without overflow
    n = len(y)
    return dict(base, net=kind, view=view, seed=seed, control=control,
                key=key(kind, base['stream'], view, seed, fold, control), **cell(pred, y[test]),
                **cell((last > 0).astype(int), y[test], 'last_'),
                **votes(full(n, test, pred, -1), full(n, test, proba, np.nan), d['meta'], fold, base['config']),
                device=str(device), **r)


# Reading
def comparator(forest, view, fold):
    """The forest row a network view is read against (fitted on the same fit windows): shape against shape; both
    against the better of level and both by effective accuracy, with its own raw side. `forest`: {(featset, fold): row}."""
    if view == 'shape':
        return forest[('shape', fold)]
    return max(forest[('level', fold)], forest[('both', fold)], key=lambda r: r['eff'])


def gate(rows, ref, swapped=False):
    """The power of one network, view and fold on the unfiltered stream, over its seeds, against its comparator forest
    row `ref`. It has power if all N_SEEDS seeds are there, they sit on one side of 50 % raw, none collapsed, and the
    mean effective accuracy is within POWER_GAP of the forest and above POWER_FLOOR (a forest near chance gates
    nothing); where the test session is after the swap (`swapped`), that side must be the forest's. `why`: what failed.
    A seed with two rows (two runs written into one file) is not read at all: the cell is not complete."""
    eff = [r['eff'] for r in rows]
    sides = {bool(r['acc'] >= 0.5) for r in rows}
    coll = any(r['collapsed'] for r in rows)
    mean = float(np.mean(eff))
    n = len({r['seed'] for r in rows})
    twice = n < len(rows)
    why = [w for w, failed in (('seeds missing', n < N_SEEDS), ('a seed twice', twice), ('collapsed', coll),
                               ('seeds on both sides', len(sides) > 1),
                               ('other side', swapped and sides == {bool(ref['acc'] < 0.5)}),
                               ('nothing shown readable', mean <= POWER_FLOOR),
                               ('below the forest', mean < ref['eff'] - POWER_GAP)) if failed]
    return dict(eff=mean, sd=float(np.std(eff)), raw=float(np.mean([r['acc'] for r in rows])), forest=float(ref['eff']),
                forest_raw=float(ref['acc']), forest_view=ref['view'], one_side=len(sides) == 1, collapsed=coll, n_seeds=n,
                complete=n >= N_SEEDS and not twice, why=why, power=not why)


def gated(path, eval_, model):
    """The defended cells (view, net, fold) the gate table lets through for this model and evaluation
    (`neural_gates.py`). Without a table, or with one that is not whole for this
    model, no defended cell is trained."""
    if path is None:
        raise SystemExit('A defended stream is trained on the cells of a gate table only: --gates neural/gate_table_phase<N>.tsv')
    with open(path, newline='') as f:
        mine = [l for l in csv.DictReader(f, delimiter='\t', quoting=csv.QUOTE_NONE) if (l['eval'], l['model']) == (eval_, model)]
    cells = [(l['view'], l['net'], l['fold']) for l in mine]
    whole = sorted(cells) == sorted((v, n, f) for f in S.MODES[eval_]['test'] for v in VIEWS for n in NETS)
    if not whole or any(l['status'] not in GATE_STATUS for l in mine):     # also: no line at all, or a cell twice
        raise SystemExit(f'{path}: the lines of {model} on {eval_} are not its cells, once each, with a known status. Refused.')
    return {c for c, l in zip(cells, mine) if l['status'] == 'gated'}


def read_rows(path):
    return [json.loads(l) for l in open(path) if l.strip()] if os.path.exists(path) else []


def report(rows):
    """One line per (control, stream, view, net, fold): the seeds' mean beside the comparator forest, and the gate's
    reading (meaningful on the `clean` stream; printed for every stream so one table is read)."""
    forest = {}
    for r in rows:
        if r['net'] == 'forest':
            forest.setdefault(r['stream'], {})[(r['view'], r['fold'])] = r
    cells = {}
    for r in rows:
        if r['net'] != 'forest':
            cells.setdefault((r['control'] or 'none', r['stream'], r['view'], r['net'], r['fold']), []).append(r)
    out = []
    for (control, stream, view, net, fold), rs in sorted(cells.items()):
        g = gate(rs, comparator(forest[stream], view, fold), rs[0].get('eval') in SWAPPED)
        out.append(dict(control=control, stream=stream, view=view, net=net, fold=fold, **g,
                        last=float(np.mean([r['last_eff'] for r in rs])), val=float(np.mean([r['val_acc'] for r in rs])),
                        train=float(np.mean([r['train_acc'] for r in rs])), chance=rs[0]['chance'],
                        seconds=float(np.mean([r['seconds'] for r in rs]))))
    return out


def print_report(rows):
    print(f"{'control':8s} {'stream':9s} {'view':5s} {'net':6s} {'fold':12s} {'eff':>6s} {'sd':>5s} {'raw':>6s} {'last':>6s} "
          f"{'forest':>6s} {'f.raw':>6s} {'val':>6s} {'train':>6s} {'chance':>6s} {'s/run':>6s}  gate")
    for r in report(rows):
        flag = 'power' if r['power'] else f"no power ({', '.join(r['why'])})"
        print(f"{r['control']:8s} {r['stream']:9s} {r['view']:5s} {r['net']:6s} {str(r['fold']):12s} {100 * r['eff']:6.1f} "
              f"{100 * r['sd']:5.1f} {100 * r['raw']:6.1f} {100 * r['last']:6.1f} {100 * r['forest']:6.1f} "
              f"{100 * r['forest_raw']:6.1f} {100 * r['val']:6.1f} "
              f"{100 * r['train']:6.1f} {100 * r['chance']:6.1f} {r['seconds']:6.0f}  {flag} (n={r['n_seeds']})")


# Driver
def device_of():
    import torch
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def run(eval_, model, streams=None, views=None, nets=None, n_seeds=N_SEEDS, folds=None, updates=UPDATES, every=EVERY,
        workers=None, control=None, keep_cache=False, build_only=False, out_root=OUT, gates=None):
    global ST, REF, CACHE, DONE
    chosen = {s: v for s, v in streams_of(model).items() if streams is None or s in streams}
    cells = gated(gates, eval_, model) if 'defended' in chosen else set()
    st = F.setup(eval_, model)
    st['model'] = model
    ST = SP.ST = st
    d = os.path.join(out_root, eval_)
    CACHE = os.path.join(out_root, 'cache', eval_, model)
    os.makedirs(CACHE, exist_ok=True)
    out = os.path.join(d, f'nn_{model}.jsonl')
    done = DONE = {r['key'] for r in read_rows(out)}
    REF = {}
    for s in chosen.values():
        REF.update(SP.reference_rows(eval_, model, s['ckey'], s['config'], CALIB))
    seeds = [PG.P.SEED + i for i in range(n_seeds)]
    neural = dict(eval=eval_, streams=streams_of(model), updates=updates, every=every, batch=BATCH, lr=LR,
                  weight_decay=WEIGHT_DECAY, val_frac=VAL_FRAC, m_vote=M_VOTE, sigma_source='train', ws_source='pooled')
    meta_path = os.path.join(d, f'nn_{model}_meta.json')
    record, builds, trainings = {}, [], []
    for fold in [f for f in st['test'] if folds is None or f in folds]:
        param, record[fold] = F.fold_params(st, fold, False)
        for stream, s in chosen.items():
            if stream == 'defended' and not any(c[2] == fold for c in cells):
                continue                     # no gated cell in this fold: the stream is neither built nor refitted
            todo = [(stream, fold, view, net, seed) for view in views_of(stream, st['kind']) if views is None or view in views
                    for net in (nets or NETS) for seed in seeds if key(net, stream, view, seed, fold, control) not in done
                    and (stream != 'defended' or (view, net, fold) in cells)]
            forest_done = all(key('forest', stream, fs, PG.P.SEED, fold) in done for fs in FEATSETS)
            trainings += todo
            cfg = stream_cfg(st, s['config'], param)
            stamp = stamp_of(st, record[fold], cfg)
            if not forest_done or (todo and not cache_ok(stream, fold, stamp)):
                builds.append((stream, s['ckey'], cfg, fold, param, stamp))
    meta = dict(st['meta'], neural=dict(neural, folds=record))
    meta['neural']['folds'] = {**check_resume(meta_path, meta, len(done)), **record}
    os.makedirs(d, exist_ok=True)
    with open(meta_path + '.tmp', 'w') as f:
        json.dump(meta, f, indent=1, default=str)
    os.replace(meta_path + '.tmp', meta_path)            # a kill mid-write must not leave a meta the resume cannot read
    TAG.clear()
    TAG.update(eval=eval_, sigma_source='train', ws_source='pooled')
    print(f"{model} [{eval_}]: {len(builds)} streams to build, {len(trainings)} trainings ({len(done)} rows done)", flush=True)
    if builds:
        V.run_pool(build_task, builds, out, min(workers or (2 if model in HEAVY else 4), len(builds)))
    if trainings and not build_only:
        device = device_of()
        loaded = (None, None)
        with open(out, 'a') as fout:
            for stream, fold, view, net, seed in trainings:
                if loaded[0] != (stream, fold):
                    loaded = ((stream, fold), load_cache(stream, fold))
                r = nn_row(loaded[1], net, view, seed, device, updates, every, control)
                fout.write(json.dumps(r) + '\n')
                fout.flush()
                print(f"  {r['key']:44s} eff {100 * r['eff']:5.1f} raw {100 * r['acc']:5.1f} last {100 * r['last_eff']:5.1f} "
                      f"val {100 * r['val_acc']:5.1f} best@{r['best_update']} [{r['seconds']:.0f}s]", flush=True)
    if not (keep_cache or build_only):
        shutil.rmtree(CACHE, ignore_errors=True)
    return out


def positive(text):
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError(f'{text}: at least 1')
    return n


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('eval', choices=EVALS)
    ap.add_argument('model')
    ap.add_argument('--streams')
    ap.add_argument('--views')
    ap.add_argument('--nets')
    ap.add_argument('--folds')
    ap.add_argument('--seeds', type=positive, default=N_SEEDS)
    ap.add_argument('--updates', type=positive, default=UPDATES)
    ap.add_argument('--every', type=positive, default=EVERY)
    ap.add_argument('--workers', type=int)
    ap.add_argument('--control', choices=['shuffled', 'blind'])
    ap.add_argument('--keep-cache', action='store_true')
    ap.add_argument('--build-only', action='store_true', help='stage 1 only: the window caches and the forest rows')
    ap.add_argument('--gates', help='the gate table: a defended cell is trained only where it says `gated`')
    ap.add_argument('--out', default=OUT, help='output root (default: neural/)')
    ap.add_argument('--report', action='store_true')
    a = ap.parse_args(argv)
    if a.report:
        print_report(read_rows(os.path.join(a.out, a.eval, f'nn_{a.model}.jsonl')))
        return 0
    PG.R.load_published('LPS22HB')
    PP.P = PG.P = PG.R.P
    S.check_swap_record()
    lists = {k: getattr(a, k).split(',') if getattr(a, k) else None for k in ('streams', 'views', 'nets', 'folds')}
    run(a.eval, a.model, n_seeds=a.seeds, updates=a.updates, every=a.every, workers=a.workers, control=a.control,
        keep_cache=a.keep_cache, build_only=a.build_only, out_root=a.out, gates=a.gates, **lists)
    return 0


if __name__ == '__main__':  # pragma: no cover
    sys.exit(main())
