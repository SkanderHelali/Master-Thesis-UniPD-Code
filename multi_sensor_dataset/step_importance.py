#!/usr/bin/env python3
"""
step_importance.py — what the forest reads on the four step-sensitive models, without the filter and at each step

VCNL4040, LIS3MDL, ADXL343 and MLX90393 are the models whose defended number moves by tens of points with the QT
step. This script gives the random forest's feature importances for them, without the
filter and with it, on the evaluations trained across the swap (`cross`, `cross_b`: four held-out folds) and on the
two trained before it (`primary` → s03, `primary04` → s04), so that a jump in accuracy can be tied to the features
the forest moved to.

Everything is the dataset's own machinery: the evaluation is loaded as frozen_eval / period_control load it, the
stream, windows and features are prelim_generic.build_stream's, the forest is apx_pipeline.rf (seed 2107491, 100
trees, min leaf 2), the step is k·σ with σ frozen on the fold's training data (frozen_eval.fold_params,
step_sweep.steps_for). Calibration is `train` everywhere (offset constants from the training sessions).

Configs per (evaluation, model, held-out fold):
  clean   no filter (the calibrated stream)
  k<k>    WNN+QT at k·σ, k = 16 (the fixed defence) and, with --sweep, every k of step_sweep.K_SWEEP

Before anything is read off a stream its per-window shape / level / both rows are recomputed and must equal every
row already on file for it (acc, n_test, n_correct), or the task is refused (signature_profile.Mismatch):
  clean → the pooled run (swap/<eval>/), k = 16 → frozen/<eval>/, every k of `primary` and `primary04` →
  step_sweep/<eval>/ (variant `raw`). In `cross` / `cross_b` the unit, slot and period forests of clean and k = 16
  must also equal period_control's rows. A k ≠ 16 in `cross` / `cross_b` has NO row on file: those accuracies are
  new, anchored only by k = 16 on the same code path (`reference` is empty in their profiles).
For `primary` at k = 16 the importances themselves are compared with signature_profile's stored profile (same
forest, seed and subsample) and must agree.

Per task (one JSON):
  featset      per-window forest on shape / level / both;
  by_rail      the same three on one rail's features at a time; by_family: one feature family at a time. These
               single-group forests are the quantity to read for "where is it";
  importance   of the `both` forest: impurity (training), and permutation importance on a held-out subsample
               scored by EFFECTIVE accuracy (`permutation`, the convention throughout: after the swap a forest can
               be consistently wrong) and by RAW accuracy against the unit labels (`permutation_raw`: negative
               where shuffling the feature moves a slot-following forest back towards 50 %). Sums by family, by
               rail and by rail × kind are sums of per-feature values, not group importances: correlated features
               share one importance between them;
  joint        the accuracy lost when a whole group of features is shuffled together on the held-out subsample
               (level, shape, each rail, each rail × kind): the held-out importance of a group, which the
               per-feature one cannot give when the group's features say the same thing (a rail's seven level
               features);
  forest       total node count; `constant` when no tree has a split (a constant defended output: every importance
               is zero and means nothing);
  top          signature_profile.top_features: the top features with a single-feature forest, a one-split stump
               and each unit's distribution on the training and the held-out windows;
  levels       per rail and SESSION, each unit's window level: quantiles and, under the filter, the bins it
               occupies in units of the step (what ties an importance to a bin edge);
  flat         the fraction of exactly flat windows per rail and unit, training and held-out;
  period       (`cross`, `cross_b`) the slot and period forests on the same windows, the XOR ceiling and the unit
               accuracy's excess over it (period_control.py): importances name features, not their cause.

Usage:  python step_importance.py run EVAL [MODEL ...] [--sweep] [--workers N]     EVAL ∈ cross, cross_b, primary, primary04
        python step_importance.py summarize
        python step_importance.py plot
Output: step_importance/profiles/<EVAL>/<MODEL>/<ckey>__<fold>.json (+ _meta.json),
        step_importance_summary.md, step_importance/fig_<MODEL>.png
"""
import os
import sys
import json
import time
import argparse

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np
from sklearn.inspection import permutation_importance

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import signature_profile as SP               # noqa: E402
import step_sweep as W                       # noqa: E402
import period_control as PC                  # noqa: E402

F = SP.F
PG, S, A = F.PG, F.S, F.PG.A
MODELS = ['VCNL4040', 'MLX90393', 'LIS3MDL', 'ADXL343']
WORKERS = {'VCNL4040': 8, 'MLX90393': 8, 'LIS3MDL': 3, 'ADXL343': 3}       # frozen/run_cross.sh's
EVALS = ['cross', 'cross_b', 'primary', 'primary04']
K_FIXED = W.SEED_K
K_SWEEP = list(W.K_SWEEP)
NAME, CALIB = W.NAME, W.CALIB
FEATSETS = SP.FEATSETS
OUT_ROOT = os.path.join(HERE, 'step_importance')
OUT = os.path.join(OUT_ROOT, 'profiles')
LEVEL_Q = [5, 25, 50, 75, 95]
TOP_BINS = 4
BIN_DECIMALS = 3
SIG_TOL = 1e-12
JOINT_REPEATS = 10
CHANCE_BAND = 0.05                           # raw accuracy within 5 points of 50: nothing to attribute
DRIVERS = ['level', 'shape', 'both', 'neither alone', 'at chance', 'constant']
RESUME_KEYS = ('n_chunks', 'n_calib_chunks', 'noise_floor', 'importance')

# set before each pool is forked, inherited by the workers
ST = None
SESSION = None
REF = {}
PERIOD_REF = {}
SIG_REF = {}
TAG = {}


# Names
def ckey(k):
    """The config key of a step: `clean` without the filter, `k16`, `k15.5`, ..."""
    return 'clean' if k is None else f'k{float(k):g}'


def k_of(ck):
    return None if ck == 'clean' else float(ck[1:])


def is_cross(eval_):
    return eval_ in PC.MODES


def ck_order(ck):
    """No filter first, then by step."""
    return (ck != 'clean', k_of(ck) or 0)


# The rows already on file
def read_rows(path):
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path) if l.strip()]


def references(eval_, model):
    """{(ckey, fold): {source: {featset: row}}} of the per-window rows on file for this evaluation and model."""
    out = {}

    def add(ck, source, r):
        out.setdefault((ck, r['fold']), {}).setdefault(source, {})[r['featset']] = r
    for r in read_rows(os.path.join(F.POOLED_OUT[eval_], f'prelim_{model}.jsonl')):
        if r['config'] == 'clean' and r['calib'] == CALIB and r['attack'] == 'per_window':
            add('clean', 'pooled', r)
    for r in read_rows(os.path.join(F.FROZEN_OUT, eval_, f'prelim_{model}.jsonl')):
        if r['config'] == NAME and r['calib'] == CALIB and r['attack'] == 'per_window':
            add(ckey(K_FIXED), 'frozen', r)
    if eval_ in W.EVALS:
        for r in read_rows(os.path.join(W.OUT, eval_, f'sweep_{model}.jsonl')):
            if r['sweep_variant'] == 'raw' and r['calib'] == CALIB and r['attack'] == 'per_window':
                add(ckey(r['sweep_k']), 'step_sweep', r)
    return out


def period_references(eval_, model):
    """{(ckey, fold): {label: row}} of period_control's shape + level rows (clean and k = 16, calibration train)."""
    out = {}
    names = {'clean': 'clean', NAME: ckey(K_FIXED)}
    for r in read_rows(os.path.join(PC.OUT, eval_, f'period_{model}.jsonl')):
        if r['config'] in names and r['calib'] == CALIB and r['featset'] == 'both':
            out.setdefault((names[r['config']], r['fold']), {})[r['label']] = r
    return out


def signature_reference(eval_, model, fold):
    """signature_profile's stored importances of the fixed defence for this fold (None when it has none)."""
    p = SP.task_file(os.path.join(SP.OUT, eval_, model), 'hyb_train', fold)
    return json.load(open(p))['importance'] if os.path.exists(p) else None


def check_rows(what, rows, refs):
    """Every reference source must hold every row and equal it; returns {source: featsets or labels checked}."""
    for source, ref in refs.items():
        for key, row in rows.items():
            r = ref.get(key)
            if r is None or not SP.same(row, r):
                raise SP.Mismatch(f"{what} {key}: {row['acc']}/{row['n_test']}/{row['n_correct']} against {source} "
                                  f"{None if r is None else (r['acc'], r['n_test'], r['n_correct'])}")
    return {source: sorted(rows) for source in refs}


# Importances
def scorer(clf, X, y):
    """Effective and raw accuracy from one prediction."""
    acc = float(np.mean(clf.predict(X) == y))
    return dict(eff=A.effective(acc), raw=acc)


def forest_size(clf):
    n = int(sum(t.tree_.node_count for t in clf.estimators_))
    return dict(n_nodes=n, n_trees=len(clf.estimators_), constant=n == len(clf.estimators_))


def importances(clf, cols, cmap, X_te, y_te, seed):
    """signature_profile.importances with the raw-accuracy permutation importance beside the effective one (the
    same shuffles: one scorer returns both), and the sums by rail × kind."""
    rng = np.random.RandomState(seed)
    sub = SP.subsample(len(y_te), SP.PERM_N, rng)
    pi = permutation_importance(clf, X_te[sub], y_te[sub], scoring=scorer, n_repeats=SP.PERM_REPEATS,
                                random_state=seed, n_jobs=1)
    imp = {c: float(v) for c, v in zip(cols, clf.feature_importances_)}
    perm = {name: {c: dict(mean=float(m), std=float(s))
                   for c, m, s in zip(cols, pi[name].importances_mean, pi[name].importances_std)}
            for name in ('eff', 'raw')}
    out = dict(impurity=imp, permutation=perm['eff'], permutation_raw=perm['raw'], base=scorer(clf, X_te[sub], y_te[sub]),
               perm_n_test=int(len(sub)), perm_repeats=SP.PERM_REPEATS)
    groups = {'family': lambda c: cmap[c]['family'], 'rail': lambda c: cmap[c]['rail'],
              'group': lambda c: f"{cmap[c]['rail']} {cmap[c]['kind']}"}
    for key, of in groups.items():
        out[f'by_{key}'] = {g: dict(impurity=float(sum(imp[c] for c in cols if of(c) == g)),
                                    permutation=float(sum(perm['eff'][c]['mean'] for c in cols if of(c) == g)),
                                    permutation_raw=float(sum(perm['raw'][c]['mean'] for c in cols if of(c) == g)))
                            for g in dict.fromkeys(of(c) for c in cols)}
    return out


def feature_groups(cols, cmap):
    """{name: columns} shuffled together: `level` and `shape` over every rail, each rail, each rail × kind."""
    rails = list(dict.fromkeys(cmap[c]['rail'] for c in cols))
    out = {kind: [c for c in cols if cmap[c]['kind'] == kind] for kind in ('level', 'shape')}
    for r in rails:
        out[r] = [c for c in cols if cmap[c]['rail'] == r]
        for kind in ('level', 'shape'):
            out[f'{r} {kind}'] = [c for c in cols if cmap[c]['rail'] == r and cmap[c]['kind'] == kind]
    return {g: cs for g, cs in out.items() if cs}


def joint_permutation(clf, cols, cmap, X_te, y_te, seed):
    """The accuracy lost when every feature of a group is shuffled TOGETHER (one row permutation for the whole
    group, JOINT_REPEATS times) on the held-out subsample `importances` uses: {group: eff, eff_std, raw, raw_std},
    base − shuffled. Per-feature permutation importance cannot see a group of near-identical features (the seven
    level features of a rail): shuffling one leaves the forest the other six."""
    sub = SP.subsample(len(y_te), SP.PERM_N, np.random.RandomState(seed))
    X, y = X_te[sub], y_te[sub]
    base = scorer(clf, X, y)
    rng = np.random.RandomState(seed + 1)
    out = {}
    for g, cs in feature_groups(cols, cmap).items():
        idx = [cols.index(c) for c in cs]
        drops = {'eff': [], 'raw': []}
        for _ in range(JOINT_REPEATS):
            Xp = X.copy()
            Xp[:, idx] = X[rng.permutation(len(y))][:, idx]
            got = scorer(clf, Xp, y)
            for name in drops:
                drops[name].append(base[name] - got[name])
        out[g] = dict(n_features=len(cs), eff=float(np.mean(drops['eff'])), eff_std=float(np.std(drops['eff'])),
                      raw=float(np.mean(drops['raw'])), raw_std=float(np.std(drops['raw'])))
    return out


def check_signature(imp, ref, tol=SIG_TOL):
    """The importances against signature_profile's stored ones of the same forest; the largest difference."""
    if set(imp['impurity']) != set(ref['impurity']):
        raise SP.Mismatch('the signature profile has other features')
    d = max([abs(imp['impurity'][c] - ref['impurity'][c]) for c in imp['impurity']] +
            [abs(imp['permutation'][c]['mean'] - ref['permutation'][c]['mean']) for c in imp['permutation']])
    if d > tol:
        raise SP.Mismatch(f'importances differ from the signature profile by {d:g}')
    return dict(checked=True, max_diff=float(d))


# Where the units sit
def flat_fractions(flats, meta, te):
    """{train|test: {rail: {u1, u2}}}: the fraction of exactly flat windows (None without windows)."""
    out = {}
    for scope, mask in (('train', ~te), ('test', te)):
        out[scope] = {}
        for r in flats.columns:
            out[scope][r] = {}
            for u in (0, 1):
                m = mask & (meta.device.values == u)
                out[scope][r][f'u{u + 1}'] = float(flats[r].values[m].mean()) if m.any() else None
    return out


def level_positions(X, meta, session, prefix, steps):
    """{rail: {session: {u1, u2}}}: each unit's window level (the L_mean feature) per recording session: n, mean,
    quantiles and, under the filter, the same in units of the step with the TOP_BINS most frequent bins and their
    shares (a flat window's level is its bin centre)."""
    ses = np.asarray(session)[meta.chunk.values]
    dev = meta.device.values
    out = {}
    for r, pre in prefix.items():
        v = X[f'{pre}L_mean'].values
        step = None if steps is None else steps[r]
        out[r] = {}
        for s in dict.fromkeys(ses):
            out[r][s] = {}
            for u in (0, 1):
                x = v[(ses == s) & (dev == u)]
                if not len(x):
                    out[r][s][f'u{u + 1}'] = None
                    continue
                d = dict(n=int(len(x)), mean=float(np.mean(x)), q_pct=LEVEL_Q, q=np.percentile(x, LEVEL_Q).tolist())
                if step:
                    b, cnt = np.unique(np.round(x / step, BIN_DECIMALS), return_counts=True)
                    order = np.argsort(-cnt, kind='stable')[:TOP_BINS]
                    d.update(step=float(step), q_bin=[q / step for q in d['q']], n_bins=int(len(b)),
                             bins=[[float(b[i]), float(cnt[i] / len(x))] for i in order])
                out[r][s][f'u{u + 1}'] = d
    return out


def period_block(Xb, meta, session, te, seed, unit_row):
    """period_control on these windows: the slot and period forests, the XOR ceiling and the unit's excess."""
    lab = PC.labels(meta, session)
    out = {lb: A.fit_eval(Xb[~te], lab[lb][~te], Xb[te], lab[lb][te], seed) for lb in ('slot', 'period')}
    out['ceiling'] = PC.ceiling(out['slot']['eff'], out['period']['eff'])
    out['excess'] = unit_row['eff'] - out['ceiling']
    return out


# One task: one config, one held-out fold
def work(task):
    ck, k, cfg, fold, sigma = task
    t0 = time.time()
    seed = PG.P.SEED
    PG.SIGMA = sigma                                     # this fold's frozen σ (the stream's mae_sigma_* divide by it)
    SP.set_gain(ck)                                      # offset calibration, explicitly
    X, meta, flats, utility, const_info = PG.build_stream(cfg, CALIB, fold)
    prefix = dict(PG.LAYOUT['prefix'])
    cols = list(X.columns)
    cmap = SP.column_map(cols, prefix)
    sub = SP.subsets(cmap)
    y = meta.device.values
    te = (meta.session == fold).values
    tr = ~te
    if te.sum() == 0 or len(np.unique(y[te])) < 2:
        raise ValueError(f"{ST['model']} {ck} fold {fold}: no held-out windows of both units")
    Xa = X.values
    col_idx = {c: i for i, c in enumerate(cols)}

    def view(cs):
        return Xa[:, [col_idx[c] for c in cs]]
    what = f"{ST['model']} {TAG['eval']} {ck} fold {fold}"
    steps = cfg[2]
    prof = dict(model=ST['model'], eval=TAG['eval'], ckey=ck, k=k, config=cfg[0], wnn=cfg[1], calib=CALIB, fold=fold,
                rails=list(ST['rails']), prefix=prefix, steps=steps, sigma=sigma,
                step_lsb=None if steps is None else W.in_lsb(steps, PG.RES), const=const_info, utility=utility,
                paced=PG.SPEC.get('paced', 'host'), ws=PG.WS, n_train=int(tr.sum()), n_test=int(te.sum()),
                n_features=len(cols), columns=cmap, sessions=list(dict.fromkeys(SESSION)),
                test_sessions=list(dict.fromkeys(np.asarray(SESSION)[meta.chunk.values[te]])),
                **{a: b for a, b in TAG.items() if a != 'eval'})
    forests = {}
    prof['featset'] = {}
    for fs in FEATSETS:
        Xf = view(sub['featset'][fs])
        forests[fs] = SP.fit(Xf[tr], y[tr], seed)
        prof['featset'][fs] = SP.score(forests[fs], Xf[te], y[te])
    prof['reference'] = check_rows(what, prof['featset'], REF.get((ck, fold), {}))
    prof['by_rail'] = {r: {fs: SP.fit_eval(view(cs)[tr], y[tr], view(cs)[te], y[te], seed) for fs, cs in d.items()}
                       for r, d in sub['by_rail'].items()}
    prof['by_family'] = {fam: SP.fit_eval(view(cs)[tr], y[tr], view(cs)[te], y[te], seed)
                         for fam, cs in sub['by_family'].items()}
    both = sub['featset']['both']
    Xb = view(both)
    prof['forest'] = forest_size(forests['both'])
    imp = importances(forests['both'], both, cmap, Xb[te], y[te], seed)
    prof['importance'] = imp
    prof['joint'] = joint_permutation(forests['both'], both, cmap, Xb[te], y[te], seed)
    sig = SIG_REF.get(fold) if k == K_FIXED else None
    prof['signature_check'] = check_signature(imp, sig) if sig else dict(checked=False)
    prof['top'] = [] if prof['forest']['constant'] else \
        SP.top_features(forests['both'], both, cmap, imp, Xb[tr], y[tr], Xb[te], y[te], seed)
    prof['levels'] = level_positions(X, meta, SESSION, prefix, steps)
    prof['flat'] = flat_fractions(flats, meta, te)
    if is_cross(TAG['eval']):
        prof['period'] = period_block(Xb, meta, SESSION, te, seed, prof['featset']['both'])
        rows = dict(unit=prof['featset']['both'], slot=prof['period']['slot'], period=prof['period']['period'])
        pref = PERIOD_REF.get((ck, fold))
        prof['period']['reference'] = check_rows(what + ' period', rows, {'period_control': pref} if pref else {})
    prof['seconds'] = round(time.time() - t0, 1)
    print(f"  done {ck:6s} {fold:12s} both {prof['featset']['both']['acc']:.4f} "
          f"({', '.join(prof['reference']) or 'no row on file'}), {len(cols)} features, {prof['seconds']:.0f}s", flush=True)
    return prof


# Driver
def setup(eval_, model):
    """(st, the recording session of every chunk): a cross mode is loaded as period_control loads it, so the
    chunks' sessions survive the relabelling to fold groups."""
    if is_cross(eval_):
        return PC.setup(eval_, model)
    st = F.setup(eval_, model)
    return st, [c['label'] for c in st['chunks']]


def plan(sigma, sweep):
    """[(k, config)] of one fold: no filter, the fixed step, then (with `sweep`) the other steps."""
    ks = [K_FIXED] + ([k for k in K_SWEEP if k != K_FIXED] if sweep else [])
    return [(None, ('clean', False, None))] + [(k, (NAME, True, W.steps_for(sigma, k, PG.RES))) for k in ks]


def run(eval_, model, sweep=False, workers=None, out_root=None):
    global ST, SESSION, REF, PERIOD_REF, SIG_REF
    if model not in MODELS:
        raise SystemExit(f'{model}: not one of {MODELS}')
    st, session = setup(eval_, model)
    st['model'] = model
    ST, SESSION = st, session
    REF = references(eval_, model)
    PERIOD_REF = period_references(eval_, model) if is_cross(eval_) else {}
    SIG_REF = {f: signature_reference(eval_, model, f) for f in st['test']}
    d = os.path.join(out_root or OUT, eval_, model)
    os.makedirs(d, exist_ok=True)
    tasks, record = [], {}
    for fold in st['test']:
        sigma, record[fold] = F.fold_params(st, fold, False)
        for k, cfg in plan(sigma, sweep):
            if not os.path.exists(SP.task_file(d, ckey(k), fold)):
                tasks.append((ckey(k), k, cfg, fold, sigma))
    meta = dict(st['meta'], importance=dict(eval=eval_, name=NAME, calib=CALIB, folds=record, sigma_source='train',
                                            ws_source='pooled', top_n=SP.TOP_N, perm_n=SP.PERM_N,
                                            perm_repeats=SP.PERM_REPEATS, joint_repeats=JOINT_REPEATS,
                                            level_q=LEVEL_Q))
    n_done = sum(1 for p in os.listdir(d) if p.endswith('.json') and p != '_meta.json')
    F.PP.check_resume(os.path.join(d, '_meta.json'), meta, n_done, RESUME_KEYS)
    SP.write_json(os.path.join(d, '_meta.json'), json.loads(json.dumps(meta, default=str)), indent=1)
    TAG.clear()
    TAG.update(eval=eval_, sigma_source='train', ws_source='pooled')
    print(f"{model} [{eval_}]: folds {st['test']}; {len(tasks)} tasks ({n_done} done)", flush=True)
    if tasks:
        SP.run_pool(work, tasks, d, min(workers or WORKERS[model], len(tasks)))
    return d


# Reading the profiles back
def load(out_root=None):
    """{model: {(eval, fold): {ckey: profile}}} of everything that has run: models in MODELS order, folds in EVALS
    order, configs with no filter first and then by step."""
    root = out_root or OUT
    got = {}
    for ev in EVALS:
        for m in SP.models_done(ev, root):
            for ck, folds in SP.load_profiles(ev, m, root)[0].items():
                for fold, p in folds.items():
                    got.setdefault(m, {}).setdefault((ev, fold), {})[ck] = p
    out = {}
    for m in [m for m in MODELS if m in got]:
        out[m] = {key: {ck: got[m][key][ck] for ck in sorted(got[m][key], key=ck_order)}
                  for key in sorted(got[m], key=lambda t: (EVALS.index(t[0]), t[1]))}
    return out


def short(session):
    return session.replace('_swapped', '')


def fold_title(prof):
    train = [s for s in prof['sessions'] if s not in prof['test_sessions']]
    return f"test {' + '.join(map(short, prof['test_sessions']))} (train {' + '.join(map(short, train))})"


def col_title(ck):
    return 'no filter' if ck == 'clean' else f'{k_of(ck):g}σ'


CROSS_ABBR = {'chip': 'hi', 'slot': 'lo'}      # trained across the swap, below 50 is not "follows the slot"


def raw_cell(prof):
    """Raw accuracy of the shape + level forest with step_sweep's state; `const` for a constant defended output.
    Trained across the swap the same thresholds are marked hi / lo: both layouts are in training, so a raw
    accuracy below 50 is a misread period, not the position."""
    c = prof['featset']['both']
    state = W.state(c['acc'], c['rec0'], c['rec1'])
    st = 'const' if prof['forest']['constant'] else CROSS_ABBR.get(state, W.ABBR[state]) if 'period' in prof \
        else W.ABBR[state]
    return f"{100 * c['acc']:.1f} {st}"


def period_base_rate(prof):
    """The larger share of the held-out windows recorded in one period (before or after the swap). A forest that
    knows the slot and nothing about the period scores this, or 100 minus this, against the unit labels."""
    lev = next(iter(prof['levels'].values()))
    n = {s: sum(d[u]['n'] for u in ('u1', 'u2') if d[u]) for s, d in lev.items() if s in prof['test_sessions']}
    before = sum(v for s, v in n.items() if s in S.PRE) / sum(n.values())
    return max(before, 1 - before)


def eff_cell(c):
    """Effective accuracy, the raw one in brackets below 50, `co` for a collapsed forest; — without a forest."""
    if c is None:
        return '—'
    s = f"{100 * c['eff']:.1f}"
    if c['acc'] < 0.5:
        s += f" [{100 * c['acc']:.1f}]"
    if W.state(c['acc'], c['rec0'], c['rec1']) == 'collapsed':
        s += ' co'
    return s


def top_cell(t):
    """A feature: its share of the forest's impurity importance, and the raw % of a forest on it alone."""
    return f"`{t['column']}` {100 * t['impurity']:.0f} % ({100 * t['single']['acc']:.0f})"


def by_impurity(prof, n):
    """The n features the forest splits on most (signature_profile.top_features keeps the top by impurity)."""
    return sorted([t for t in prof['top'] if t['rank_imp']], key=lambda t: t['rank_imp'])[:n]


def group_cell(prof, g):
    """A group at one config: its share of the impurity importance / the raw accuracy left when the whole group
    is shuffled on the held-out subsample (towards 50 = the forest needed it)."""
    if prof['forest']['constant']:
        return 'const'
    if g not in prof['joint']:
        return ''
    left = prof['importance']['base']['raw'] - prof['joint'][g]['raw']
    by = prof['importance']['by_group']                  # rail × kind; `level` / `shape` = that kind over every rail
    share = by[g]['impurity'] if g in by else sum(v['impurity'] for name, v in by.items() if name.endswith(' ' + g))
    return f"{100 * share:.0f} % / {100 * left:.1f}"


def bins_cell(d, n=2):
    """A unit's level in a session: its most frequent bins (in steps) with their shares, or its median unfiltered."""
    if d is None:
        return '—'
    if 'bins' not in d:
        return f"{d['q'][LEVEL_Q.index(50)]:.4g}"
    return ', '.join(f'{b:g} ({100 * s:.0f} %)' for b, s in d['bins'][:n])


def table(header, rows):
    return ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)] + ['| ' + ' | '.join(r) + ' |' for r in rows]


def driver(prof):
    """What the shape + level forest's result rests on: the group (level or shape, over every rail) whose joint
    shuffle removes at least half of the raw accuracy's distance to 50 on the held-out subsample; `both` when
    either does, `neither alone` when neither does, `at chance` within CHANCE_BAND of 50, `constant` for a
    constant defended output."""
    if prof['forest']['constant']:
        return 'constant'
    base = prof['importance']['base']['raw']
    d0 = abs(base - 0.5)
    if d0 < CHANCE_BAND:
        return 'at chance'
    gone = {g: d0 - abs(base - prof['joint'][g]['raw'] - 0.5) >= 0.5 * d0 for g in ('level', 'shape')}
    if gone['level'] and gone['shape']:
        return 'both'
    return 'level' if gone['level'] else 'shape' if gone['shape'] else 'neither alone'


def driver_table(data):
    """Per model, training (across the swap / before it) and config (no filter / WNN+QT at any step): the number
    of tasks by `driver`."""
    order = [(a, b) for a in ('across the swap', 'before → after') for b in ('no filter', 'WNN+QT')]
    rows = []
    for m, folds in data.items():
        c = {}
        for (ev, _), profs in folds.items():
            for ck, p in profs.items():
                key = ('across the swap' if is_cross(ev) else 'before → after', 'no filter' if ck == 'clean' else 'WNN+QT')
                c.setdefault(key, dict.fromkeys(DRIVERS, 0))[driver(p)] += 1
        rows += [[m, a, b, str(sum(c[(a, b)].values()))] + [str(n) if n else '' for n in c[(a, b)].values()]
                 for a, b in order if (a, b) in c]
    return table(['model', 'trained', 'config', 'tasks'] + DRIVERS, rows)


def edge_cell(lo, hi):
    """A level range in steps; * when a bin edge (QT rounds to the nearest step: every half) lies inside it."""
    return f"{lo:.2f}–{hi:.2f}{' *' if np.floor(lo + 0.5) != np.floor(hi + 0.5) else ''}"


def edge_table(profs, rails):
    """Per rail and step: the lowest and highest unfiltered median level over the units and sessions, divided by
    the step ([] without the unfiltered profile or without a filtered one)."""
    cks = [ck for ck in profs if ck != 'clean']
    if 'clean' not in profs or not cks:
        return []
    rows = []
    for r in rails:
        med = [d['q'][LEVEL_Q.index(50)] for ses in profs['clean']['levels'][r].values() for d in ses.values() if d]
        steps = [profs[ck]['steps'][r] for ck in cks]
        rows.append([r] + ['—' if not st else edge_cell(min(med) / st, max(med) / st) for st in steps])
    return table(['rail'] + [col_title(ck) for ck in cks], rows)


def flat_cell(prof, rail):
    """The share of exactly flat held-out windows on a rail, unit 1 / unit 2, in %."""
    f = prof['flat']['test'][rail]
    return '/'.join('—' if f[u] is None else f'{100 * f[u]:.0f}' for u in ('u1', 'u2'))


def group_table(profs, rails):
    """One held-out fold, a row per config: a forest on one group of features at a time, the flat windows per
    rail and, trained across the swap, the period control."""
    cross = any('period' in p for p in profs.values())
    head = ['config', 'shape + level', 'shape', 'level'] + [f'{r} {k}' for r in rails for k in ('level', 'shape', 'flat')] \
        + (['slot', 'period', 'ceiling', 'excess', 'period base rate'] if cross else [])
    rows = []
    for ck, p in profs.items():
        per = p.get('period')
        row = [col_title(ck)] + [eff_cell(p['featset'][fs]) for fs in ('both', 'shape', 'level')]
        for r in rails:
            row += [eff_cell(p['by_rail'][r]['level']), eff_cell(p['by_rail'][r]['shape']), flat_cell(p, r)]
        if cross:
            row += [eff_cell(per['slot']), eff_cell(per['period']), f"{100 * per['ceiling']:.1f}",
                    f"{100 * per['excess']:+.1f}", f'{100 * period_base_rate(p):.1f}'] if per else [''] * 5
        rows.append(row)
    return table(head, rows)


def model_section(model, folds):
    cks = sorted({ck for profs in folds.values() for ck in profs}, key=ck_order)
    fixed = ckey(K_FIXED)
    pair = [ck for ck in ('clean', fixed) if ck in cks]
    any_prof = next(iter(next(iter(folds.values())).values()))
    rails = any_prof['rails']
    titles = {key: fold_title(next(iter(profs.values()))) for key, profs in folds.items()}
    L = [f'## {model}', '',
         f"Rails: {', '.join(rails)}; window {any_prof['ws']} samples; {any_prof['n_features']} features "
         f"({any_prof['paced']}-paced).", '',
         '### Accuracy by step', '',
         'Raw % against the unit labels, shape + level forest, per window.', '']
    L += table(['held-out'] + [col_title(ck) for ck in cks],
               [[titles[key]] + [raw_cell(profs[ck]) if ck in profs else '' for ck in cks]
                for key, profs in folds.items()])
    L += ['', '### One group of features at a time, by step', '',
          'Effective % of a forest trained on that group alone (raw in brackets below 50; co = collapsed). '
          '`flat` = the share of exactly flat held-out windows on that rail, unit 1 / unit 2, in %: the shape '
          'features take the same value on every flat window, so a shape forest under the filter reads which unit toggles '
          'between two bins. Trained across the swap: the slot and period forests on the same windows, the '
          'ceiling slot + period can reach, the unit forest above it, and the period base rate of the held-out '
          'fold: where the slot is read at 100 %, a forest with no information on the period scores that base '
          'rate or 100 minus it against the unit labels, not 50.', '']
    for key, profs in folds.items():
        L += [f'**{titles[key]}**', ''] + group_table(profs, rails) + ['']
    L += ['### Top features of the shape + level forest: no filter against 16σ', '',
          "Share of the forest's impurity importance (sklearn's feature_importances_, from the training windows); "
          'in brackets the raw % on the held-out fold of a forest on that feature alone. `<rail>L_<x>` is a level '
          'feature, `<rail>_<x>` a shape feature.', '']
    rows = []
    for key, profs in folds.items():
        for ck in pair:
            if ck in profs:
                p = profs[ck]
                top = by_impurity(p, 5)
                rows.append([titles[key], col_title(ck)] +
                            (['constant output: no split'] + [''] * 4 if p['forest']['constant']
                             else [top_cell(t) for t in top] + [''] * (5 - len(top))))
    L += table(['held-out', 'config', '1', '2', '3', '4', '5'], rows)
    L += ['', '### Importance by rail and kind, across the steps', '',
          "Each cell: the group's share of the impurity importance (where the forest splits, on the training "
          'windows) / the raw accuracy left when the whole group is shuffled together on the held-out windows '
          f'(a subsample of up to {SP.PERM_N}, so the unshuffled value can differ slightly from the first row). '
          'A group whose shuffling brings the accuracy to 50 is the one the result rests on, above or below '
          'chance; one whose shuffling changes nothing is not used on the held-out fold, whatever its share.', '']
    for key, profs in folds.items():
        present = list(profs)
        groups = list(dict.fromkeys(g for p in profs.values() for g in p['importance']['by_group']))
        L += [f'**{titles[key]}**', '']
        rows = [['raw accuracy'] + [raw_cell(profs[ck]) for ck in present]]
        rows += [[g] + [group_cell(profs[ck], g) for ck in present]
                 for g in (['level', 'shape'] if len(rails) > 1 else []) + groups]
        rows.append(['top feature'] + [('—' if profs[ck]['forest']['constant'] else f"`{by_impurity(profs[ck], 1)[0]['column']}`")
                                       for ck in present])
        L += table([''] + [col_title(ck) for ck in present], rows) + ['']
    L += ['### Where the units sit: no filter and 16σ', '',
          "Each unit's window level per recording session. No filter: the median, in the rail's unit. 16σ: in "
          'steps, the most frequent bins and their share of the windows. Two units in the same bin are '
          'indistinguishable by level; a bin apart, or a unit split between two bins, is what a level feature reads.', '']
    for key, profs in folds.items():
        shown = [ck for ck in pair if ck in profs]
        p = profs[shown[0]] if shown else None
        if p is None:
            continue
        ses = list(next(iter(p['levels'].values())))
        rows = []
        for r in rails:
            for ck in shown:
                q = profs[ck]
                step = '' if q['steps'] is None else ('—' if q['steps'][r] is None else f"{q['steps'][r]:g}")
                rows.append([r, col_title(ck), step] + [f"u1 {bins_cell(q['levels'][r][s]['u1'])}; "
                                                         f"u2 {bins_cell(q['levels'][r][s]['u2'])}" for s in ses])
        L += [f'**{titles[key]}**', '']
        L += table(['rail', 'config', 'step'] + [f"{short(s)}{' (held-out)' if s in p['test_sessions'] else ''}" for s in ses],
                   rows) + ['']
    L += ['### The unfiltered level in steps, by step', '',
          'Per rail, the lowest and highest median level over the units and sessions (no filter, the fold\'s '
          'calibration), divided by the step. QT rounds to the nearest whole step, so a bin edge sits at every '
          'half: * = an edge lies inside the range, so units or sessions fall into different bins there, or a '
          'window toggles between two.', '']
    for key, profs in folds.items():
        t = edge_table(profs, rails)
        if t:
            L += [f'**{titles[key]}**', ''] + t + ['']
    return L


def counts(data):
    """(tasks, tasks with a row on file, tasks whose importances were checked against the signature profile)."""
    profs = [p for folds in data.values() for cfgs in folds.values() for p in cfgs.values()]
    return len(profs), sum(1 for p in profs if p['reference']), sum(1 for p in profs if p['signature_check']['checked'])


def summarize(out=os.path.join(HERE, 'step_importance_summary.md'), out_root=None):
    data = load(out_root)
    n, n_ref, n_sig = counts(data)
    L = ['# Feature importances of the step-sensitive models: VCNL4040, MLX90393, LIS3MDL, ADXL343', '',
         'Random forest (100 trees, seed 2107491) on per-window shape + level features, calibration from the '
         'training sessions; `no filter` is the calibrated stream, `kσ` is WNN+QT with the step k·σ, σ frozen on the '
         "fold's training data. States, trained before the swap: ch = chip (raw ≥ 60), sl = slot (raw ≤ 40: after "
         'the swap the forest follows the position). Trained across the swap the same thresholds are marked hi '
         'and lo: both layouts are in training, so below 50 is a misread period, not the position. cha = chance, '
         'co = collapsed (one class for every window), const = constant defended output (no tree has a split). '
         'Script: step_importance.py.', '',
         f'{n} tasks; {n_ref} recomputed a per-window row already on file and equal it; {n - n_ref} have no row on '
         f'file (steps other than 16σ trained across the swap: new accuracies); {n_sig} importance vectors equal '
         "signature_profile's stored ones.", '']
    if not data:
        L.append('No profiles yet.')
    else:
        L += ['## What each result rests on', '',
              'Tasks by the group of features (level or shape, over every rail) whose joint shuffle on the '
              'held-out windows removes at least half of the raw accuracy\'s distance to 50: `both` when either '
              f'does, `neither alone` when neither does, `at chance` within {100 * CHANCE_BAND:g} points of 50, '
              '`constant` for a constant defended output. Trained across the swap, `level` also covers the '
              'tasks where the level gives the slot only and the unit accuracy is the period base rate.', '']
        L += driver_table(data) + ['']
    for m, folds in data.items():
        L += model_section(m, folds) + ['']
    open(out, 'w').write('\n'.join(L).rstrip('\n') + '\n')
    return out


# Figures
def group_colours(groups):
    """{group: (colour, alpha)}: one colour per rail, level solid and shape pale."""
    import matplotlib.pyplot as plt
    rails = list(dict.fromkeys(g.rsplit(' ', 1)[0] for g in groups))
    cmap = plt.get_cmap('tab10')
    return {g: (cmap(rails.index(g.rsplit(' ', 1)[0]) % 10), 1.0 if g.endswith(' level') else 0.45) for g in groups}


def top_panel(ax, prof, colours, n=8):
    """Horizontal bars: the features the forest splits on most (impurity importance); beside each bar the raw %
    of a forest on that feature alone, on the held-out fold."""
    ax.set_xlabel('impurity importance (%)')
    if prof is None:
        ax.set_title('not run', fontsize=9)
        ax.set_yticks([])
        return
    ax.set_title(f"{col_title(prof['ckey'])}: raw {raw_cell(prof)}", fontsize=9)
    if prof['forest']['constant']:
        ax.text(0.5, 0.5, 'constant output\n(no split)', ha='center', va='center', transform=ax.transAxes)
        ax.set_yticks([])
        return
    top = by_impurity(prof, n)[::-1]
    for i, t in enumerate(top):
        c, a = colours[f"{t['rail']} {t['kind']}"]
        ax.barh(i, 100 * t['impurity'], color=c, alpha=a)
        ax.text(100 * t['impurity'], i, f" alone {100 * t['single']['acc']:.0f} %", va='center', fontsize=6)
    ax.margins(x=0.25)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([t['column'] for t in top], fontsize=7)


def step_panel(ax, profs, colours):
    """Stacked bars per config: the share of the impurity importance by rail × kind (nothing for a constant
    output); the raw accuracy as a line on the same 0–100 axis."""
    cks = list(profs)
    bottom = np.zeros(len(cks))
    for g, (c, a) in colours.items():
        h = np.array([100 * profs[ck]['importance']['by_group'].get(g, dict(impurity=0.0))['impurity'] for ck in cks])
        ax.bar(range(len(cks)), h, bottom=bottom, color=c, alpha=a, label=g)
        bottom += h
    ax.plot(range(len(cks)), [100 * profs[ck]['featset']['both']['acc'] for ck in cks], 'k-o', ms=5, lw=1.2,
            mec='w', mew=0.8, label='raw accuracy')
    ax.axhline(50, color='k', ls=':', lw=0.8)
    ax.set_xticks(range(len(cks)))
    ax.set_xticklabels([col_title(ck) for ck in cks], fontsize=8)
    ax.set_ylim(0, 105)
    ax.set_ylabel('%')


def plot(out_root=None, fig_dir=OUT_ROOT):
    """One sheet per model: per held-out fold the top features without the filter and at 16σ, and the importance
    by rail × kind with the raw accuracy across the steps."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    paths = []
    for m, folds in load(out_root).items():
        groups = list(dict.fromkeys(g for profs in folds.values() for p in profs.values()
                                    for g in p['importance']['by_group']))
        colours = group_colours(groups)
        fig, axes = plt.subplots(len(folds), 3, figsize=(18, 2.9 * len(folds) + 0.8), squeeze=False,
                                 gridspec_kw=dict(width_ratios=[1, 1, 1.5]))
        for i, profs in enumerate(folds.values()):
            title = fold_title(next(iter(profs.values())))
            top_panel(axes[i][0], profs.get('clean'), colours)
            top_panel(axes[i][1], profs.get(ckey(K_FIXED)), colours)
            step_panel(axes[i][2], profs, colours)
            axes[i][0].set_ylabel(title, fontsize=8)
            axes[i][2].set_title('share of the impurity importance (bars), raw accuracy (line)', fontsize=9)
        handles, labels = axes[0][2].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=min(len(labels), 9), fontsize=8)
        fig.suptitle(f'{m}: what the forest reads, without the filter and by step (impurity importance)',
                     fontsize=12)
        fig.tight_layout(rect=(0, 0.03, 1, 0.98))
        os.makedirs(fig_dir, exist_ok=True)
        p = os.path.join(fig_dir, f'fig_{m}.png')
        fig.savefig(p, dpi=120)
        plt.close(fig)
        paths.append(p)
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('eval', choices=EVALS)
    r.add_argument('models', nargs='*')
    r.add_argument('--sweep', action='store_true', help='every k of the step sweep, not only 16')
    r.add_argument('--workers', type=int)
    sub.add_parser('summarize')
    sub.add_parser('plot')
    a = ap.parse_args(argv)
    if a.cmd == 'summarize':
        print(summarize())
        return 0
    if a.cmd == 'plot':
        print('\n'.join(plot()))
        return 0
    PG.R.load_published('LPS22HB')
    F.PP.P = PG.P = PG.R.P
    S.check_swap_record()
    failed = []
    for m in a.models or MODELS:
        try:
            run(a.eval, m, a.sweep, a.workers)
        except Exception as e:                         # the queue goes on; the model is named in the log
            failed.append(m)
            print(f'FAILED {m} [{a.eval}]: {type(e).__name__}: {e}', flush=True)
    return 1 if failed else 0


if __name__ == '__main__':  # pragma: no cover
    sys.exit(main())
