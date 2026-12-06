#!/usr/bin/env python3
"""
vote_observer.py: the persistent observer as a VOTE over per-window predictions

The persistent observer (`apx_pipeline.random_group_average`, the `persist` rows) averages the
FEATURES of M windows drawn at random within one chunk of one unit and trains a new forest on the averages.
It is not an upper bound on what an adversary who sees M windows can do: for LTR390 and VEML7700 it scores
below the per-window adversary, because averaging removes the per-window texture those
models leak. Here the same groups of windows are classified by the per-window forest itself, trained on the
training sessions' windows as in the `per_window` rows, and the group's verdict is

    vote_major   the majority of the M hard predictions (a tie, possible for even M, falls to vote_prob;
                 `n_ties` counts them);
    vote_prob    the mean of the M class-1 probabilities, class 1 when it is above 0.5.

A per-window adversary that is right on p > 0.5 of the windows votes right on almost every group once M is
large, so the vote is the natural upper bound of the two observers; where it is below the per-window number,
the per-window errors are correlated within a chunk.

What is held fixed, so the rows are comparable with frozen/<eval>/prelim_<MODEL>.jsonl:
* `frozen_eval.setup` / `fold_params` / `fold_configs`: the same defended streams with the QT step frozen on
  the fold's training data, calibration `train`, feature set `both`, the same windows, the
  same forest (seed 2107491, 100 trees, min leaf 2). Before any vote the per-window row is recomputed and must
  equal the reference row (`acc`, `n_test`, `n_correct`) — frozen/<eval>/ for the defence, the pooled run for
  `clean`, whose rows frozen/ shares (`ws_source: pooled`) — or the model is refused;
* the groups: `random_groups` draws them exactly as `random_group_average` does, with the same RNG seed
  (`persist_rng`), per (chunk, unit, session); the number of test groups must equal the `persist` row's
  `n_test`, and that row's accuracy is copied into each vote row as `persist_acc` for the reader.

Evaluations: identity (s01 ↔ s02), primary (s01 + s02 → s03), primary04 (s01 + s02 → s04 clean). Configs: the
fixed defence (pressure hyb_0.35; others hyb_k16) and clean. M ∈ {16, 64, 128}.

Usage:  python vote_observer.py EVAL [MODEL ...] [--workers N]
Output: vote/<EVAL>/prelim_<MODEL>.jsonl (the frozen rows' schema; attack ∈ per_window, vote_major, vote_prob;
        n_test = groups, n_train = the forest's training windows), vote/<EVAL>/prelim_<MODEL>_meta.json
"""
import os
import sys
import json
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd
from sklearn.metrics import recall_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import frozen_eval as F                      # noqa: E402

PG, PP, S, A, E = F.PG, F.PP, F.S, F.PG.A, F.E
EVALS = ['identity', 'primary', 'primary04']
M_VOTE = [16, 64, 128]
FIXED = {'pressure': 'hyb_0.35', 'generic': 'hyb_k16'}
FEATSET, CALIB = 'both', 'train'
OUT = os.path.join(HERE, 'vote')
HEAVY = ['ENS160', 'LTR390', 'LIS3MDL', 'ADXL343', 'MSA311', 'LIS3DH', 'TMAG5273']
MIN_GROUPS = 10                              # prelim_generic's rule for a persist row

# set before each pool is forked, inherited by the workers
ST = None                                    # frozen_eval.setup's state
REF = {}                                     # (config, fold, attack, M) -> reference row
TAG = {}


class Mismatch(RuntimeError):
    """The recomputed per-window row differs from the reference: the pipeline is not the frozen one."""


def kind(model):
    return 'pressure' if model in S.PRESSURE else 'generic'


def configs_of(model):
    return [FIXED[kind(model)], 'clean']


def workers_of(model):
    return 3 if model in HEAVY else (9 if kind(model) == 'pressure' else 8)


# The reference rows
def reference_rows(eval_, model, config, featset=FEATSET):
    """{(config, fold, attack, M): row} of the calib-train per_window and persist rows of one feature set: from
    frozen/<eval>/ for a σ-dependent config, from the pooled run for the shared `clean` rows."""
    d = F.POOLED_OUT[eval_] if config in F.SIGMA_FREE else os.path.join(F.FROZEN_OUT, eval_)
    out = {}
    for l in open(os.path.join(d, f'prelim_{model}.jsonl')):
        r = json.loads(l)
        if r['config'] == config and r['calib'] == CALIB and r['featset'] == featset \
                and r['attack'] in ('per_window', 'persist'):
            out[(config, r['fold'], r['attack'], int(r['M']))] = r
    return out


# The groups, drawn as apx_pipeline.random_group_average draws them
def persist_rng(M, name, calib, seed):
    """prelim_generic / prelim_pressure's RNG for the persist rows of one config, calibration and M."""
    return np.random.RandomState(seed + 101 * M + sum(map(ord, name)) + len(calib))


def random_groups(meta, M, rng):
    """[(window indices, device, session)] in random_group_average's order, consuming the RNG as it does, so
    averaging X over each index set gives that function's rows."""
    out = []
    for (ci, dev, ses), sub in meta.groupby(['chunk', 'device', 'session']):
        idx = sub.index.values
        if len(idx) < M:
            continue
        perm = rng.permutation(len(idx))
        for i in range(0, len(idx) - M + 1, M):
            out.append((idx[perm[i:i + M]], dev, ses))
    return out


def vote(pred, proba, groups, fold):
    """(majority verdicts, probability verdicts, labels, ties) over the groups of the held-out fold.
    pred / proba are indexed like meta (train windows may hold anything: no test group reaches them)."""
    maj, prb, y, ties = [], [], [], 0
    for idx, dev, ses in groups:
        if ses != fold:
            continue
        p1 = float(np.mean(proba[idx]))
        share = float(np.mean(pred[idx]))
        if share == 0.5:
            ties += 1
            m = int(p1 > 0.5)
        else:
            m = int(share > 0.5)
        maj.append(m)
        prb.append(int(p1 > 0.5))
        y.append(int(dev))
    return np.array(maj, int), np.array(prb, int), np.array(y, int), ties


def score(pred, y):
    """apx_pipeline.fit_eval's metric block for given predictions."""
    pred, y = np.asarray(pred), np.asarray(y)
    acc = float(np.mean(pred == y)) if len(y) else float('nan')
    rec = recall_score(y, pred, average=None, labels=[0, 1], zero_division=0)
    return dict(acc=acc, eff=A.effective(acc), rec0=float(rec[0]), rec1=float(rec[1]),
                n_test=int(len(y)), n_correct=int((pred == y).sum()))


def same(row, ref, tol=1e-12):
    return abs(float(row['acc']) - float(ref['acc'])) <= tol and int(row['n_test']) == int(ref['n_test']) \
        and int(row['n_correct']) == int(ref['n_correct'])


def skipped(ref):
    return ref is None or bool(ref.get('skipped'))


# One task: one config, one held-out fold
def build(cfg, fold):
    """The pipeline's own stream for this kind: (X both-view, meta, base fields)."""
    name = cfg[0]
    if ST['kind'] == 'pressure':
        X, meta, utility, const_info = PP.build_stream(cfg, CALIB, fold)
        cols = A.feature_columns(list(X.columns))[FEATSET]
        steps = dict(temp_step=cfg[2], press_step=cfg[3])
    else:
        X, meta, flats, utility, const_info = PG.build_stream(cfg, CALIB, fold)
        prefixes = [PG.LAYOUT['prefix'][r] for r in PG.SPEC['rails']]
        cols = E.views(list(X.columns), prefixes)[FEATSET]
        steps = dict(steps=json.dumps(cfg[2]))
    base = dict(sensor=ST['model'], config=name, wnn=cfg[1], **steps, calib=CALIB, task=f'{name}|{CALIB}|{fold}',
                const=json.dumps(const_info), **utility, fold=fold, **TAG)
    return X[cols].values, meta, base


def work(task):
    cfg, fold = task
    name = cfg[0]
    Xb, meta, base = build(cfg, fold)
    y = meta.device.values
    te = (meta.session == fold).values
    tr = ~te
    clf = A.rf(PG.P.SEED).fit(Xb[tr], y[tr])
    pred = np.full(len(y), -1, int)
    proba = np.full(len(y), np.nan)
    pred[te] = clf.predict(Xb[te])
    proba[te] = clf.predict_proba(Xb[te])[:, list(clf.classes_).index(1)]
    base.update(n_train=int(tr.sum()), n_windows_test=int(te.sum()))
    pw = dict(base, featset=FEATSET, attack='per_window', M=1, **score(pred[te], y[te]))
    ref = REF.get((name, fold, 'per_window', 1))
    if ref is None or not same(pw, ref):
        raise Mismatch(f"{ST['model']} {name} fold {fold}: per-window row {pw['acc']}/{pw['n_test']}/{pw['n_correct']} "
                       f"against reference {None if ref is None else (ref['acc'], ref['n_test'], ref['n_correct'])}")
    rows = [dict(pw, reproduces=True)]
    for M in M_VOTE:
        groups = random_groups(meta, M, persist_rng(M, name, CALIB, PG.P.SEED))
        maj, prb, yg, ties = vote(pred, proba, groups, fold)
        pr = REF.get((name, fold, 'persist', M))
        if not skipped(pr) and int(pr['n_test']) != len(yg):
            raise Mismatch(f"{ST['model']} {name} fold {fold} M={M}: {len(yg)} test groups, the persist row has {pr['n_test']}")
        extra = dict(persist_acc=None if skipped(pr) else float(pr['acc']),
                     persist_n_train=None if skipped(pr) else int(pr['n_train']), n_groups_test=int(len(yg)))
        if len(yg) < MIN_GROUPS or len(np.unique(yg)) < 2:
            rows += [dict(base, featset=FEATSET, attack=a, M=M, skipped=True, **extra) for a in ('vote_major', 'vote_prob')]
            continue
        rows.append(dict(base, featset=FEATSET, attack='vote_major', M=M, n_ties=ties, **score(maj, yg), **extra))
        rows.append(dict(base, featset=FEATSET, attack='vote_prob', M=M, **score(prb, yg), **extra))
    print(f"  done {base['task']:36s} {len(rows):3d} rows  per-window {pw['acc']:.4f} reproduced", flush=True)
    return rows


def run_pool(fn, tasks, out_path, workers):
    """swap_eval.run_pool, but the first failure cancels what has not started and is re-raised."""
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('fork')) as ex, open(out_path, 'a') as fout:
        futs = [ex.submit(fn, t) for t in tasks]
        try:
            for fut in as_completed(futs):
                for r in fut.result():
                    fout.write(json.dumps(r) + '\n')
                fout.flush()
        except BaseException:
            for f in futs:
                f.cancel()
            raise


# Driver
def run(eval_, model, workers=None, out_root=OUT):
    global ST, REF
    st = F.setup(eval_, model)
    st['model'] = model
    ST = st
    names = configs_of(model)
    REF = {}
    for n in names:
        REF.update(reference_rows(eval_, model, n))
    record, tasks = {}, []
    for f in st['test']:
        param, record[f] = F.fold_params(st, f, False)
        tasks += [(c, f) for c in F.fold_configs(st, param, names)]
    d = os.path.join(out_root, eval_)
    os.makedirs(d, exist_ok=True)
    out = os.path.join(d, f'prelim_{model}.jsonl')
    done = {json.loads(l)['task'] for l in open(out)} if os.path.exists(out) else set()
    tasks = [t for t in tasks if f'{t[0][0]}|{CALIB}|{t[1]}' not in done]
    meta = dict(st['meta'], vote=dict(eval=eval_, configs=names, M=M_VOTE, featset=FEATSET, calib=CALIB,
                                      sigma_source='train', ws_source='pooled', folds=record))
    S.write_meta(d, model, meta)
    TAG.clear()
    TAG.update(sigma_source='train', ws_source='pooled', frozen_eval=eval_)
    print(f"{model} [{eval_}]: folds {st['test']}; {len(tasks)} tasks ({len(done)} done)", flush=True)
    run_pool(work, tasks, out, workers or workers_of(model))
    return out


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
    for m in models:
        run(a.eval, m, a.workers)
    return 0


if __name__ == '__main__':  # pragma: no cover
    sys.exit(main())
