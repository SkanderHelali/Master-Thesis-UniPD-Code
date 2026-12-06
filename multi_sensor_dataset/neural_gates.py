#!/usr/bin/env python3
"""
neural_gates.py: the gate table, which defended cells the networks are trained and read on

One line per defended cell (evaluation, model, view, network, fold), read from the unfiltered rows of
neural/<EVAL>/nn_<MODEL>.jsonl:
* `gated`: the same network and fold has power on the unfiltered stream (`neural_adversary.gate`), in the same view;
  for the `both` view of a pressure pair, whose unfiltered stream is read in the shape view only, in the shape view;
* `no power`, with what failed. The cell is not trained;
* `refused`: the identity check refused the model on this evaluation. Named by hand (--refused), from its log;
* `incomplete`: unfiltered rows are missing (a step that failed or has not run). The table is then NOT written:
  the step is rerun first, and a cell is never left incomplete by choice.

The table of a phase is written once, before its first defended training. An existing table is not
overwritten, and a selection (--models, --evals) only prints: a table never covers a part of its phase.

Usage:  python neural_gates.py [--phase 1|2] [--refused EVAL:MODEL,...] [--models A,B] [--evals a,b] [--root neural]
        python neural_gates.py [--phase 1|2] --check      (exit 0 if the written table is what the rows give)
Output: neural/gate_table_phase<N>.tsv
"""
import os
import sys
import argparse
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import neural_adversary as N                 # noqa: E402

PHASES = {1: ['BMP280', 'LPS22HB', 'MS5607', 'TSL2591', 'SGP40', 'VL53L0X', 'ENS160', 'VEML7700', 'LTR390', 'AGS02MA',
              'TMAG5273', 'MSA311'],
          2: ['LIS3DH'],
          3: ['APDS9960', 'VCNL4040', 'MLX90393', 'LIS3MDL']}
MODELS = [m for phase in sorted(PHASES) for m in PHASES[phase]]
NUMBERS = ['eff', 'sd', 'raw', 'forest', 'forest_raw']
COLUMNS = ['eval', 'model', 'view', 'net', 'fold', 'status', 'why', 'gate_view', 'forest_view', 'n_seeds'] + NUMBERS


def gate_view(view, kind):
    """The unfiltered view that gates a defended view."""
    return view if view in N.views_of('clean', kind) else 'shape'


def cells(eval_, model, rows, refused=False):
    """The defended cells of one model on one evaluation, each with its gate's reading."""
    kind = N.SP.kind(model)
    forest, nets = {}, {}
    for r in rows:
        if r['stream'] != 'clean' or r['control']:
            continue
        if r['net'] == 'forest':
            forest[(r['view'], r['fold'])] = r
        else:
            nets.setdefault((r['view'], r['net'], r['fold']), []).append(r)
    out = []
    for fold in N.S.MODES[eval_]['test']:
        for view in N.VIEWS:
            gv = gate_view(view, kind)
            for net in N.NETS:
                base = dict(eval=eval_, model=model, view=view, net=net, fold=fold, gate_view=gv)
                rs = nets.get((gv, net, fold))
                if refused:
                    out.append(dict(base, status='refused', why='identity check'))
                elif not rs or any((fs, fold) not in forest for fs in N.FEATSETS):
                    out.append(dict(base, status='incomplete', why='no unfiltered rows'))
                else:
                    g = N.gate(rs, N.comparator(forest, gv, fold), eval_ in N.SWAPPED)
                    status = 'gated' if g['power'] else 'no power' if g['complete'] else 'incomplete'
                    out.append({**base, **{k: g[k] for k in COLUMNS if k in g}, 'status': status, 'why': ', '.join(g['why'])})
    return out


def table(evals, models, refused=(), root=N.OUT):
    out = []
    for eval_ in evals:
        for model in models:
            rows = N.read_rows(os.path.join(root, eval_, f'nn_{model}.jsonl'))
            out += cells(eval_, model, rows, (eval_, model) in refused)
    return out


def text(lines):
    def cell(v):
        return f'{v:.4f}' if isinstance(v, float) else str(v)
    return ''.join('\t'.join(row) + '\n' for row in [COLUMNS] + [[cell(l.get(k, '')) for k in COLUMNS] for l in lines])


def write(lines, path):
    with open(path + '.tmp', 'w') as f:
        f.write(text(lines))
    os.replace(path + '.tmp', path)


def check(path, phase, root=N.OUT):
    """True if the table is, to the byte, what the result rows give today (its refused models taken from it): whole,
    written by this code, and not edited since. The defended runner asks before it trains."""
    if not os.path.exists(path):
        return False
    with open(path, newline='') as f:
        was = f.read()
    lines = [dict(zip(COLUMNS, l.split('\t'))) for l in was.splitlines()[1:]]
    refused = {(l['eval'], l['model']) for l in lines if l.get('status') == 'refused'}
    return was == text(table(N.EVALS, PHASES[phase], refused, root))


def pairs(text):
    out = []
    for item in text.split(','):
        eval_, _, model = item.partition(':')
        if eval_ not in N.EVALS or model not in MODELS:
            raise argparse.ArgumentTypeError(f'{item}: EVAL:MODEL')
        out.append((eval_, model))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', type=int, choices=sorted(PHASES), default=1)
    ap.add_argument('--refused', type=pairs, default=[], help='EVAL:MODEL the identity check refused (Mismatch in its log)')
    ap.add_argument('--models', help='print these models of the phase only; nothing is written')
    ap.add_argument('--evals', help='print these evaluations only; nothing is written')
    ap.add_argument('--check', action='store_true', help='compare the written table with the result rows; nothing is written')
    ap.add_argument('--root', default=N.OUT)
    a = ap.parse_args(argv)
    path = os.path.join(a.root, f'gate_table_phase{a.phase}.tsv')
    if a.check:
        ok = check(path, a.phase, a.root)
        print(f'{path}: ' + ('what the result rows give' if ok else 'NOT what the result rows give, or not written'))
        return 0 if ok else 1
    models = a.models.split(',') if a.models else PHASES[a.phase]
    lines = table(a.evals.split(',') if a.evals else N.EVALS, models, a.refused, a.root)
    for status, n in sorted(Counter(l['status'] for l in lines).items()):
        print(f'{n:5d} {status}')
    missing = sorted({(l['eval'], l['model']) for l in lines if l['status'] == 'incomplete'})
    if missing:
        print('incomplete, the table is not written: ' + ', '.join(f'{e}:{m}' for e, m in missing))
        return 1
    if a.models or a.evals:
        print('a selection, the table is not written')
        return 0
    if os.path.exists(path):
        raise SystemExit(f'{path} exists: the table is written once, before the first defended training.')
    write(lines, path)
    print(f'-> {path} ({len(lines)} defended cells)')
    return 0


if __name__ == '__main__':  # pragma: no cover
    sys.exit(main())
