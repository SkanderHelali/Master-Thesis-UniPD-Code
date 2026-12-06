#!/usr/bin/env python3
"""
step_importance_shape.py — the four step-sensitive models when the forest has no level (shape features only)

step_importance.py gives the importances of the shape + level forest. Its profiles already hold the raw accuracy
of a forest on the shape features alone and on the level features alone, per config and held-out fold; they do
not hold what the shape forest splits on. This script adds that, for every profile on file:

  overview    needs nothing new. One figure from the stored profiles: raw accuracy by step of the shape forest, the
              level forest and the shape + level forest, per model and held-out fold;
  run         per stored profile (step_importance/profiles/<EVAL>/<MODEL>/<ckey>__<fold>.json), the same stream is
              built again with the stored config (step and σ as stored), the shape forest is refitted and must
              equal the stored shape row (acc, n_test, n_correct) or the task is refused (signature_profile.Mismatch).
              Then, for THAT forest: impurity and permutation importances, the joint shuffle per rail, the top
              features with a forest on each alone (step_importance.importances / joint_permutation,
              signature_profile.top_features). The new profile is the stored one with `forest`, `importance`,
              `joint` and `top` replaced by the shape forest's, and `forest_of: shape`; everything else (the three
              accuracies, by_rail, levels, flat, period) is the stored profile's and is not recomputed;
  plot        one sheet per model, laid out as step_importance.py's: the top features of the shape forest without
              the filter and at 16σ, and its impurity by rail with its raw accuracy across the steps; the level
              forest and the shape + level forest are drawn beside it as thin lines;
  steps       [MODEL ...] [--k 14 15 16]: one sheet per model with the top features of the shape forest without the
              filter and at each of the steps, side by side (step_importance/fig_<MODEL>_shape_steps.png), to see
              what moves from one step to the next. Under each title, the rails the reading rests on by the
              held-out shuffle, since the bars are the impurity and often name another rail;
  summarize   the accuracies of the three forests by step, and what the shape forest rests on.

Reading the sheets: raw accuracy is against the unit labels. Trained before the swap, below 50 % follows the slot.
Trained across the swap on the MLX90393 the number is a period accuracy, to be read against the period base rate
printed beside the fold. A forest near 50 % still has impurity bars: they are
splits on features that carry nothing, and the tick says `≈50`; `const` marks a forest without a split.

Usage:  python step_importance_shape.py overview
        python step_importance_shape.py run EVAL [MODEL ...] [--workers N]
        python step_importance_shape.py plot
        python step_importance_shape.py summarize
Output: step_importance/fig_featsets_by_step.png, step_importance/profiles_shape/<EVAL>/<MODEL>/<ckey>__<fold>.json,
        step_importance/fig_<MODEL>_shape.png, step_importance_shape_summary.md
"""
import os
import sys
import time
import argparse

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import step_importance as SI                 # noqa: E402

SP, W, PG, F, S = SI.SP, SI.W, SI.PG, SI.F, SI.S
FEATSET = 'shape'
OUT = os.path.join(SI.OUT_ROOT, 'profiles_shape')
SUMMARY = os.path.join(HERE, 'step_importance_shape_summary.md')
OVERVIEW = 'fig_featsets_by_step.png'
LINES = {'both': ('#2a78d6', 'shape + level'), 'level': ('#1baf7a', 'level features only'),
         'shape': ('#eb6834', 'shape features only')}

# set before the pool is forked, inherited by the workers
STORED = {}                                  # {(ckey, fold): the stored profile of step_importance.py}
MODEL = None


# One task: the shape forest of one stored profile
def work(task):
    ck, fold = task
    stored = STORED[task]
    t0 = time.time()
    seed = PG.P.SEED
    PG.SIGMA = stored['sigma']
    SP.set_gain(ck)
    X, meta, _, _, _ = PG.build_stream((stored['config'], stored['wnn'], stored['steps']), SI.CALIB, fold)
    cols = list(X.columns)
    cmap = SP.column_map(cols, dict(PG.LAYOUT['prefix']))
    shape = SP.subsets(cmap)['featset'][FEATSET]
    y = meta.device.values
    te = (meta.session == fold).values
    Xs = X[shape].values
    clf = SP.fit(Xs[~te], y[~te], seed)
    what = f"{MODEL} {stored['eval']} {ck} fold {fold}"
    checked = SI.check_rows(what, {FEATSET: SP.score(clf, Xs[te], y[te])}, {'step_importance': stored['featset']})
    size = SI.forest_size(clf)
    imp = SI.importances(clf, shape, cmap, Xs[te], y[te], seed)
    prof = dict(stored, forest_of=FEATSET, forest=size, importance=imp,
                joint=SI.joint_permutation(clf, shape, cmap, Xs[te], y[te], seed), signature_check=dict(checked=False),
                shape_check=checked, n_features=len(shape),
                top=[] if size['constant'] else SP.top_features(clf, shape, cmap, imp, Xs[~te], y[~te], Xs[te], y[te], seed))
    prof['seconds'] = round(time.time() - t0, 1)
    print(f"  done {ck:6s} {fold:12s} shape {stored['featset'][FEATSET]['acc']:.4f} (the stored row), "
          f"{len(shape)} features, {prof['seconds']:.0f}s", flush=True)
    return prof


def run(eval_, model, workers=None, out_root=None, stored_root=None):
    global STORED, MODEL
    if model not in SI.MODELS:
        raise SystemExit(f'{model}: not one of {SI.MODELS}')
    stored, meta = SP.load_profiles(eval_, model, stored_root or SI.OUT)
    if not stored:
        raise SystemExit(f'{model} [{eval_}]: no profile of step_importance.py on file.')
    SI.setup(eval_, model)                               # loads the evaluation: the pipeline module's state
    STORED = {(ck, fold): p for ck, folds in stored.items() for fold, p in folds.items()}
    MODEL = model
    d = os.path.join(out_root or OUT, eval_, model)
    os.makedirs(d, exist_ok=True)
    tasks = [t for t in sorted(STORED, key=lambda t: (t[1], SI.ck_order(t[0]))) if not os.path.exists(SP.task_file(d, *t))]
    SP.write_json(os.path.join(d, '_meta.json'), dict(meta or {}, shape_forest=dict(featset=FEATSET, stored=len(STORED))),
                  indent=1)
    print(f"{model} [{eval_}]: {len(STORED)} stored profiles; {len(tasks)} tasks", flush=True)
    if tasks:
        SP.run_pool(work, tasks, d, min(workers or SI.WORKERS[model], len(tasks)))
    return d


# Reading back
def as_shape(prof):
    """The profile as step_importance's cells and panels read it, with the shape forest's accuracy in the place of
    the shape + level one; the three stored rows stay under `stored_featset`. In memory only: a file never says
    this."""
    return dict(prof, featset=dict(prof['featset'], both=prof['featset'][FEATSET]), stored_featset=prof['featset'])


def load(out_root=None):
    """step_importance.load of the shape profiles, each seen through `as_shape`."""
    return {m: {key: {ck: as_shape(p) for ck, p in profs.items()} for key, profs in folds.items()}
            for m, folds in SI.load(out_root or OUT).items()}


def near_chance(prof):
    return abs(prof['featset'][FEATSET]['acc'] - 0.5) < SI.CHANCE_BAND


def tick(prof):
    """The step, and what an accuracy of about 50 % is: a forest without a split, or one that reads nothing."""
    return SI.col_title(prof['ckey']) + ('\nconst' if prof['forest']['constant'] else '\n≈50' if near_chance(prof) else '')


def fold_label(prof):
    """The fold, with the period base rate where the training crosses the swap (the uninformed value there)."""
    base = f"\nperiod base rate {100 * SI.period_base_rate(prof):.1f} %" if 'period' in prof else ''
    return SI.fold_title(prof) + base


# Figures
def overview(stored_root=None, fig_dir=SI.OUT_ROOT):
    """Raw accuracy by step of the three forests, per model (columns) and held-out fold (rows), from the stored
    profiles of step_importance.py. Returns the path, or None when nothing is on file."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data = SI.load(stored_root)
    if not data:
        return None
    keys = list(dict.fromkeys(k for folds in data.values() for k in folds))
    fig, axes = plt.subplots(len(keys), len(data), figsize=(4.6 * len(data), 2.3 * len(keys) + 1.0), squeeze=False,
                             sharey=True)
    for j, (m, folds) in enumerate(data.items()):
        for i, key in enumerate(keys):
            ax, profs = axes[i][j], folds.get(key, {})
            ax.axhline(50, color='#52514e', ls=':', lw=0.8)
            x = range(len(profs))
            for fs, style in (('both', dict(lw=5, alpha=0.35, solid_capstyle='round')),
                              ('level', dict(lw=1.4, ls='--', marker='s', ms=3.5)),
                              ('shape', dict(lw=1.8, marker='o', ms=4.5, mec='w', mew=0.8))):
                ax.plot(x, [100 * p['featset'][fs]['acc'] for p in profs.values()], color=LINES[fs][0], label=LINES[fs][1],
                        **style)
            ax.set_ylim(-3, 103)
            ax.set_xticks(list(x))
            ax.set_xticklabels([SI.col_title(ck).replace('no filter', 'none') for ck in profs], fontsize=6.5)
            ax.grid(axis='y', color='#ecebe6', lw=0.6)
            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)
            if profs:
                p = next(iter(profs.values()))
                ax.set_title((m + ': ' if i == 0 else '') + fold_label(p).replace('\n', ', '), fontsize=7.5, loc='left')
            if j == 0:
                ax.set_ylabel('raw accuracy, %', fontsize=8)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=9, frameon=False)
    fig.suptitle('The step-sensitive models: the forest without the level, with the level only, and with both, by step',
                 fontsize=12, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    os.makedirs(fig_dir, exist_ok=True)
    path = os.path.join(fig_dir, OVERVIEW)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot(out_root=None, fig_dir=SI.OUT_ROOT):
    """One sheet per model: per held-out fold the top features of the shape forest without the filter and at 16σ,
    and its impurity by rail with its raw accuracy across the steps (step_importance's panels)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    paths = []
    for m, folds in load(out_root).items():
        groups = list(dict.fromkeys(g for profs in folds.values() for p in profs.values()
                                    for g in p['importance']['by_group']))
        colours = SI.group_colours(groups)
        fig, axes = plt.subplots(len(folds), 3, figsize=(18, 2.9 * len(folds) + 0.8), squeeze=False,
                                 gridspec_kw=dict(width_ratios=[1, 1, 1.5]))
        for i, profs in enumerate(folds.values()):
            SI.top_panel(axes[i][0], profs.get('clean'), colours)
            SI.top_panel(axes[i][1], profs.get(SI.ckey(SI.K_FIXED)), colours)
            ax = axes[i][2]
            SI.step_panel(ax, profs, colours)
            for fs, ls in (('level', '--'), ('both', ':')):
                ax.plot(range(len(profs)), [100 * p['stored_featset'][fs]['acc'] for p in profs.values()], color='0.45',
                        ls=ls, lw=1.0, label=LINES[fs][1] + ': raw accuracy')
            ax.set_xticklabels([tick(p) for p in profs.values()], fontsize=7)
            ax.set_ylim(-3, 105)
            axes[i][0].set_ylabel(fold_label(next(iter(profs.values()))), fontsize=8)
            ax.set_title('shape forest: share of its impurity importance (bars), its raw accuracy (line)', fontsize=9)
        handles, labels = axes[0][2].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=min(len(labels), 8), fontsize=8)
        fig.suptitle(f'{m}: what the forest reads without the level (shape features only), without the filter and by step',
                     fontsize=12)
        fig.tight_layout(rect=(0, 0.03, 1, 0.98))
        os.makedirs(fig_dir, exist_ok=True)
        p = os.path.join(fig_dir, f'fig_{m}_shape.png')
        fig.savefig(p, dpi=120)
        plt.close(fig)
        paths.append(p)
    return paths


STEPS = (14, 15, SI.K_FIXED)                   # the by-step sheet: the steps set beside the unfiltered stream


def rests_on(prof):
    """{rail: raw accuracy left} for the rails a reading rests on: shuffling the rail's shape features together on
    the held-out subsample removes at least half of the raw accuracy's distance to 50. Empty for a forest without a
    split and for one within the chance band, which has nothing to attribute."""
    base = prof['importance']['base']['raw'] if not prof['forest']['constant'] else 0.5
    if abs(base - 0.5) < SI.CHANCE_BAND:
        return {}
    return {g[:-len(' shape')]: base - j['raw'] for g, j in prof['joint'].items()
            if g.endswith(' shape') and j['raw'] / (base - 0.5) >= 0.5}


def rest_text(prof):
    """The second title line of a panel of the by-step sheet: what the held-out shuffle says, beside the impurity."""
    if prof['forest']['constant']:
        return 'no split'
    if abs(prof['importance']['base']['raw'] - 0.5) < SI.CHANCE_BAND:
        return 'within 5 points of 50: the splits carry nothing'
    rails = rests_on(prof)
    if not rails:
        return 'held-out shuffle: no single rail'
    return 'held-out shuffle: rests on ' + ', '.join(f'{r} (leaves {100 * left:.0f} %)' for r, left in rails.items())


def plot_steps(steps=STEPS, models=None, out_root=None, fig_dir=SI.OUT_ROOT):
    """One sheet per model: per held-out fold the top features of the shape forest without the filter and at each
    of `steps`, side by side, so that what moves from one step to the next can be read along a row. The bars are
    the impurity importance (training windows); the second title line is the held-out shuffle (`rest_text`)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    cks = ['clean'] + [SI.ckey(k) for k in steps]
    paths = []
    for m, folds in load(out_root).items():
        if models and m not in models:
            continue
        groups = list(dict.fromkeys(g for profs in folds.values() for p in profs.values()
                                    for g in p['importance']['by_group']))
        colours = SI.group_colours(groups)
        fig, axes = plt.subplots(len(folds), len(cks), figsize=(6.2 * len(cks), 3.1 * len(folds) + 0.8), squeeze=False)
        for i, profs in enumerate(folds.values()):
            for j, ck in enumerate(cks):
                prof = profs.get(ck)
                SI.top_panel(axes[i][j], prof, colours)
                if prof is not None:
                    axes[i][j].set_title(axes[i][j].get_title() + '\n' + rest_text(prof), fontsize=8)
            axes[i][0].set_ylabel(fold_label(next(iter(profs.values()))), fontsize=8)
        fig.legend(handles=[Patch(color=c, alpha=a, label=g) for g, (c, a) in colours.items()], loc='lower center',
                   ncol=min(len(colours), 8), fontsize=8)
        fig.suptitle(f'{m}: the shape forest\'s top features without the filter and at '
                     + ', '.join(SI.col_title(ck) for ck in cks[1:])
                     + ' (bars: impurity importance; "alone": raw % of a forest on that feature alone)', fontsize=12)
        fig.tight_layout(rect=(0, 0.03, 1, 0.98))
        os.makedirs(fig_dir, exist_ok=True)
        p = os.path.join(fig_dir, f'fig_{m}_shape_steps.png')
        fig.savefig(p, dpi=120)
        plt.close(fig)
        paths.append(p)
    return paths


# Summary
def acc_cell(c):
    return f"{100 * c['acc']:.1f}"


def summarize(out=SUMMARY, stored_root=None, out_root=None):
    stored, shape = SI.load(stored_root), load(out_root)
    n_shape = sum(len(profs) for folds in shape.values() for profs in folds.values())
    n_stored = sum(len(profs) for folds in stored.values() for profs in folds.values())
    L = ['# The step-sensitive models without the level: shape features only\n',
         'Raw accuracy % per window against the unit labels. Trained before the swap, below 50 follows the slot; '
         'trained across it, read the MLX90393 against the period base rate. The three forests\' accuracies are the '
         'stored ones of step_importance.py; the importances are those of the shape forest, refitted and equal to '
         f'its stored row ({n_shape} of {n_stored} profiles on file). Sheets: step_importance/fig_<MODEL>_shape.png; '
         f'overview: step_importance/{OVERVIEW}. Script: step_importance_shape.py.\n']
    for m, folds in stored.items():
        L += [f'## {m}\n', '### Raw accuracy by step: shape / level / shape + level\n']
        cks = sorted({ck for profs in folds.values() for ck in profs}, key=SI.ck_order)
        rows = [[SI.fold_title(next(iter(profs.values())))]
                + [' / '.join(acc_cell(profs[ck]['featset'][fs]) for fs in ('shape', 'level', 'both')) if ck in profs else '—'
                   for ck in cks] for profs in folds.values()]
        L += SI.table(['held-out fold'] + [SI.col_title(ck) for ck in cks], rows) + ['']
        if m not in shape:
            continue
        L += ['### What the shape forest rests on, by step\n',
              'Per rail: its share of the shape forest\'s impurity importance / the raw accuracy left when the rail\'s '
              'shape features are shuffled together on the held-out subsample. `const`: no split. A cell of a forest '
              'within 5 points of 50 % names splits that carry nothing.\n']
        for key, profs in shape[m].items():
            first = next(iter(profs.values()))
            rails = [g for g in first['joint'] if g.endswith(' ' + FEATSET)]
            head = ['rail'] + [tick(p).replace('\n', ' ') for p in profs.values()]
            rows = [['raw accuracy'] + [acc_cell(p['featset'][FEATSET]) for p in profs.values()]]
            rows += [[g] + [SI.group_cell(p, g) for p in profs.values()] for g in rails]
            tops = [f"{SI.col_title(ck)}: " + (', '.join(SI.top_cell(t) for t in SI.by_impurity(profs[ck], 3)) or 'no split')
                    for ck in ('clean', SI.ckey(SI.K_FIXED)) if ck in profs]
            L += [f'**{fold_label(first).replace(chr(10), ", ")}**\n'] + SI.table(head, rows) \
                + ['', 'Top features (share of impurity, raw % alone): ' + '; '.join(tops) + '\n']
    with open(out, 'w') as f:
        f.write('\n'.join(L).rstrip() + '\n')
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('eval', choices=SI.EVALS)
    r.add_argument('models', nargs='*')
    r.add_argument('--workers', type=int)
    for name in ('overview', 'plot', 'summarize'):
        sub.add_parser(name)
    t = sub.add_parser('steps')
    t.add_argument('models', nargs='*')
    t.add_argument('--k', type=float, nargs='+')
    a = ap.parse_args(argv)
    if a.cmd == 'overview':
        print(overview())
        return 0
    if a.cmd == 'plot':
        print('\n'.join(plot()))
        return 0
    if a.cmd == 'steps':
        print('\n'.join(plot_steps(a.k or STEPS, a.models)))
        return 0
    if a.cmd == 'summarize':
        print(summarize())
        return 0
    PG.R.load_published('LPS22HB')
    F.PP.P = PG.P = PG.R.P
    S.check_swap_record()
    failed = []
    for m in a.models or SI.MODELS:
        try:
            run(a.eval, m, a.workers)
        except Exception as e:                         # the queue goes on; the model is named in the log
            failed.append(m)
            print(f'FAILED {m} [{a.eval}]: {type(e).__name__}: {e}', flush=True)
    return 1 if failed else 0


if __name__ == '__main__':  # pragma: no cover
    sys.exit(main())
