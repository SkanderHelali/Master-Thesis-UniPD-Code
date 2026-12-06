#!/usr/bin/env python3
"""
seed_spread.py — the fixed defence's verdicts over forest seeds

Every forest behind the verdicts has one seed, the pipeline's SEED. This reruns the fixed
defence (vote_observer.FIXED: `hyb_0.35` for the pressure pairs, `hyb_k16` otherwise; calibration `train`;
the step frozen on the fold's training data) with the sweep module's SEED raised by k:

* `frozen_eval.run_eval` with that seed, the fixed config only, `M_PERSIST = [16]` → per_window rows (shape, level,
  both) and the averaging observer at M = 16 (shape, both), into seed_spread/<eval>/seed<k>/;
* `vote_observer.run` with the same seed and `M_VOTE = [16]`, its reference rows being that seed's rows, so every
  vote also re-checks that seed's per-window forest → seed_spread/vote/seed<k>/<eval>/.

The seed moves the forest and the observers' group draw (prelim_generic / prelim_pressure / vote_observer all take
`P.SEED`); the defence and the windows are deterministic. Offset 0 is the base seed's run: `control` reruns it into a
temporary folder and requires `frozen/<eval>`'s and `vote/<eval>`'s rows back exactly.

Reading: per model and evaluation over the five seeds (offset 0 from frozen/ and
vote/), the per-window effective accuracy with and without the level, the two observers at M = 16, and how many
seeds hold per window (the larger of `both` and `shape` at or below 56 % before rounding, no collapsed cell) and
against all three (that and both observers at or below 56 %, none collapsed). The reported counts stay offset 0's.

Usage:  python seed_spread.py run EVAL [MODEL ...] [--seeds 1,2,3,4] [--workers N]
        python seed_spread.py control EVAL MODEL [--workers N]
        python seed_spread.py summarize [--seeds 1,2,3,4]
Output: seed_spread/<eval>/seed<k>/prelim_<MODEL>.jsonl (+ _meta.json), seed_spread/vote/seed<k>/<eval>/…,
        seed_spread/seed_spread.csv and seed_spread_summary.md
"""
import argparse
import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vote_observer as V                    # noqa: E402
import summarize_swap as SWS                 # noqa: E402

F, PG, PP, S = V.F, V.PG, V.PP, V.S
OUT = os.path.join(HERE, 'seed_spread')
SUMMARY = os.path.join(HERE, 'seed_spread_summary.md')
EVALS = ['primary', 'primary04']
SEEDS = [1, 2, 3, 4]
M = 16
BAND = 56.0
FEATSETS = ('both', 'shape')
CSV_COLUMNS = ['model', 'eval', 'seed', 'pw_both', 'pw_shape', 'avg16', 'vote16', 'coll_pw', 'coll_obs',
               'holds_pw', 'holds_all']


def fixed(model):
    return V.FIXED[V.kind(model)]


def seed_dir(root, eval_, k):
    return os.path.join(root, eval_, f'seed{k}')


def vote_root(root, k):
    return os.path.join(root, 'vote', f'seed{k}')


def reference_rows_from(d):
    """vote_observer.reference_rows, reading the rows of directory d (one seed's run_eval output)."""
    def ref(eval_, model, config, featset=V.FEATSET):
        out = {}
        for line in open(os.path.join(d, f'prelim_{model}.jsonl')):
            r = json.loads(line)
            if r['config'] == config and r['calib'] == V.CALIB and r['featset'] == featset \
                    and r['attack'] in ('per_window', 'persist'):
                out[(config, r['fold'], r['attack'], int(r['M']))] = r
        return out
    return ref


def run_seed(eval_, model, k, workers, root=OUT, base_seed=None):
    """The fixed config at SEED + k: run_eval, then the vote on that seed's rows. Every hook is put back."""
    P = PG.P
    base = P.SEED if base_seed is None else base_seed
    d = seed_dir(root, eval_, k)
    saved = (P.SEED, PG.M_PERSIST, PP.M_PERSIST, V.M_VOTE, V.reference_rows, V.configs_of)
    try:
        P.SEED = base + k
        PG.M_PERSIST = [M]
        PP.M_PERSIST = [M]
        F.run_eval(eval_, model, d, workers, names=[fixed(model)], calibs=[V.CALIB])
        V.M_VOTE = [M]
        V.reference_rows = reference_rows_from(d)
        V.configs_of = lambda m: [fixed(m)]
        V.run(eval_, model, workers, vote_root(root, k))
    finally:
        P.SEED, PG.M_PERSIST, PP.M_PERSIST, V.M_VOTE, V.reference_rows, V.configs_of = saved
    return d


def archive_rows(eval_, model, frozen_root=None, vote_ref_root=None):
    """(run_eval rows, vote rows) of the base seed for the fixed config at M = 16 and per window."""
    paths = (os.path.join(frozen_root or os.path.join(F.FROZEN_OUT, eval_), f'prelim_{model}.jsonl'),
             os.path.join(vote_ref_root or os.path.join(V.OUT, eval_), f'prelim_{model}.jsonl'))
    for p in paths:
        if not os.path.exists(p):
            raise FileNotFoundError(p)
    fr = pd.read_json(paths[0], lines=True)
    fr = fr[(fr.config == fixed(model)) & (fr.calib == V.CALIB)
            & (fr.attack.isin(['per_window', 'paired_level']) | ((fr.attack == 'persist') & (fr.M == M)))]
    vr = pd.read_json(paths[1], lines=True)
    vr = vr[(vr.config == fixed(model)) & (vr.M == M) & vr.attack.isin(['vote_major', 'vote_prob'])]
    return fr, vr


def control(eval_, model, workers, frozen_root=None, vote_ref_root=None, runner=None):
    """Offset 0 into a temporary folder must give the base seed's rows back. Returns (ok, report)."""
    runner = runner or run_seed
    ref, vref = archive_rows(eval_, model, frozen_root, vote_ref_root)
    with tempfile.TemporaryDirectory() as tmp:
        runner(eval_, model, 0, workers, root=tmp)
        here = pd.read_json(os.path.join(seed_dir(tmp, eval_, 0), f'prelim_{model}.jsonl'), lines=True)
        vh = pd.read_json(os.path.join(vote_root(tmp, 0), eval_, f'prelim_{model}.jsonl'), lines=True)
    vh = vh[vh.attack.isin(['vote_major', 'vote_prob'])]
    rows = S.compare_rows(here, ref)
    vote = S.compare_rows(vh, vref)
    ok = all(r[0] == r[1] == r[2] and r[1] > 0 and not r[3] for r in (rows, vote))
    return ok, dict(rows=rows, vote=vote)


# The reading
def cell(d, attack, featset, M_):
    """summarize_swap.cell of one row (eff, coll), or None."""
    g = d[(d.attack == attack) & (d.featset == featset) & (d.M == M_)]
    return SWS.cell(g) if len(g) else None


def read_seed(eval_, model, run_rows, vote_rows, seed):
    """One CSV row: the four cells of one model, evaluation and seed, and the two verdicts."""
    pw = {f: cell(run_rows, 'per_window', f, 1) for f in FEATSETS}
    avg = cell(run_rows, 'persist', 'both', M)
    vote = cell(vote_rows, 'vote_major', V.FEATSET, M)
    coll_pw = any(c is None or c['coll'] for c in pw.values())
    coll_obs = any(c is None or c['coll'] for c in (avg, vote))
    holds_pw = not coll_pw and max(c['eff'] for c in pw.values()) <= BAND
    holds_all = holds_pw and not coll_obs and max(avg['eff'], vote['eff']) <= BAND
    val = lambda c: None if c is None else round(c['eff'], 4)                     # noqa: E731
    return dict(model=model, eval=eval_, seed=seed, pw_both=val(pw['both']), pw_shape=val(pw['shape']),
                avg16=val(avg), vote16=val(vote), coll_pw=coll_pw, coll_obs=coll_obs, holds_pw=bool(holds_pw),
                holds_all=bool(holds_all))


def collect(seeds=SEEDS, root=OUT, models=None, frozen_root=None, vote_ref_root=None):
    """Every (model, evaluation, seed) with rows; offset 0 from the base seed's rows."""
    out = []
    for eval_ in EVALS:
        for model in models or sorted(set(S.PRESSURE) | set(PG.MODELS)):
            try:
                fr, vr = archive_rows(eval_, model, frozen_root and os.path.join(frozen_root, eval_),
                                      vote_ref_root and os.path.join(vote_ref_root, eval_))
            except OSError:
                continue
            out.append(read_seed(eval_, model, fr, vr, 0))
            for k in seeds:
                p = os.path.join(seed_dir(root, eval_, k), f'prelim_{model}.jsonl')
                q = os.path.join(vote_root(root, k), eval_, f'prelim_{model}.jsonl')
                if os.path.exists(p) and os.path.exists(q):
                    out.append(read_seed(eval_, model, pd.read_json(p, lines=True), pd.read_json(q, lines=True), k))
    return pd.DataFrame(out, columns=CSV_COLUMNS)


def summarize(df):
    """The markdown summary: per model and evaluation the ranges and the seeds that hold; the counts per seed."""
    lines = ['# Seed spread of the fixed defence', '',
             'Effective accuracy (%) over the seeds present (offset 0 = the base seed). pw = per window; avg/vote = the two '
             'observers at M = 16. holds: seeds holding per window / against all three, of the seeds present.', '',
             '| model | eval | seeds | pw both | pw shape | avg16 | vote16 | holds pw | holds all |',
             '|---|---|---|---|---|---|---|---|---|']
    rng = lambda s: '–' if s.isna().all() else f'{s.min():.1f}–{s.max():.1f}'      # noqa: E731
    flips = []
    for (model, eval_), g in df.groupby(['model', 'eval'], sort=True):
        n = len(g)
        lines.append(f'| {model} | {eval_} | {n} | {rng(g.pw_both)} | {rng(g.pw_shape)} | {rng(g.avg16)} | '
                     f'{rng(g.vote16)} | {int(g.holds_pw.sum())}/{n} | {int(g.holds_all.sum())}/{n} |')
        for col in ('holds_pw', 'holds_all'):
            if 0 < g[col].sum() < n:
                flips.append(f'{model} {eval_} {col}: holds at seeds {sorted(g.seed[g[col]].tolist())} of '
                             f'{sorted(g.seed.tolist())}')
    lines += ['', '## Counts per seed', '', '| eval | seed | holds pw | holds all |', '|---|---|---|---|']
    for (eval_, seed), g in df.groupby(['eval', 'seed'], sort=True):
        lines.append(f'| {eval_} | {seed} | {int(g.holds_pw.sum())} | {int(g.holds_all.sum())} |')
    lines += ['', '## Verdicts that differ between seeds', ''] + ([f'- {f}' for f in flips] or ['- none'])
    return '\n'.join(lines) + '\n'


def main(argv=None, runner=None, controller=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'control', 'summarize'])
    ap.add_argument('eval', nargs='?', choices=EVALS)
    ap.add_argument('models', nargs='*')
    ap.add_argument('--seeds', default=','.join(map(str, SEEDS)))
    ap.add_argument('--workers', type=int, default=1)
    a = ap.parse_args(argv)
    seeds = [int(x) for x in a.seeds.split(',')]
    if a.cmd == 'summarize':
        df = collect(seeds)
        os.makedirs(OUT, exist_ok=True)
        df.to_csv(os.path.join(OUT, 'seed_spread.csv'), index=False)
        with open(SUMMARY, 'w') as f:
            f.write(summarize(df))
        print(SUMMARY)
        return 0
    if a.eval is None:
        ap.error('run and control need EVAL')
    PG.R.load_published('LPS22HB')
    PP.P = PG.P = PG.R.P
    S.check_swap_record()
    if a.cmd == 'control':
        if len(a.models) != 1:
            ap.error('control takes one MODEL')
        ok, rep = (controller or control)(a.eval, a.models[0], a.workers)
        print(f"control {a.eval} {a.models[0]}: {json.dumps(rep, default=str)} -> {'OK' if ok else 'FAILED'}", flush=True)
        return 0 if ok else 1
    base = PG.P.SEED
    for m in a.models or sorted(set(S.PRESSURE) | set(PG.MODELS)):
        for k in seeds:
            (runner or run_seed)(a.eval, m, k, a.workers, base_seed=base)
    return 0


if __name__ == '__main__':  # pragma: no cover
    sys.exit(main())
