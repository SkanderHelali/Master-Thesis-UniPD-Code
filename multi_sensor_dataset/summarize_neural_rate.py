#!/usr/bin/env python3
"""
summarize_neural_rate.py — the cells that read more, with the rate taken out → neural_rate_summary.md

Reads the rows of neural_rate.py (neural/rate/<CONTROL>/<EVAL>/nn_<MODEL>.jsonl) and, for `index`, the
rows of neural/<EVAL>/nn_<MODEL>.jsonl. A cell is a network, a view and a fold; the cells are those of the scope
(`neural_rate.scope`: every view and network with a cell reading more on that evaluation). On each control a cell
is gated by `neural_gates.cells` on that control's own unfiltered rows and read by `summarize_neural.read_model`:
the gate and the reading are those of summarize_neural.py and neural_gates.py, the same code.

The outcome of a cell that reads more on `index`, the first line that applies:
* `not trained`: a row is missing on a control;
* `no power`: the gate fails on a control's unfiltered stream;
* `not separable`: the cell does not read more on `interp_only`, or reads more there on the other side of 50 %
  raw. The interpolation changes what the network reads; left open;
* `not the rate`: it reads more on `common_grid` too, on the index cell's side;
* `another reading`: it reads more on `common_grid` on the other side; reported, left open;
* `the rate`: it does not read more on `common_grid`, and Δ ≥ 5 points, where excess = network mean − comparator
  forest and Δ = excess on `interp_only` − excess on `common_grid`;
* `not resolved`: it does not read more on `common_grid` and Δ < 5 points, or Δ ≥ 5 points on a cell whose index
  seeds spread by 5 points or more (sd): a Δ of that size is inside its seeds' noise, so the cell cannot return
  `the rate`.
The side of a cell is the side of its seeds' mean raw accuracy.

Usage:  python summarize_neural_rate.py [MODEL]
Output: neural_rate_summary.md, and beside it neural_rate_cells.tsv (one line per cell and control, unrounded)
"""
import os
import sys
import csv

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import neural_rate as NR                     # noqa: E402

N, G, SN = NR.N, NR.G, NR.SN
OUT = os.path.join(HERE, 'neural_rate_summary.md')
CELLS = 'neural_rate_cells.tsv'
MODEL = 'MSA311'
DELTA = N.POWER_GAP                          # 5 points
NO_POWER, NOT_SEPARABLE, NOT_RATE, ANOTHER, RATE, NOT_RESOLVED = ('no power', 'not separable', 'not the rate',
                                                                  'another reading', 'the rate', 'not resolved')
NOT_ASKED = 'not asked'                      # the cell does not read more on index: reported, no outcome
COLUMNS = ['eval', 'model', 'view', 'net', 'fold', 'control', 'status', 'why', 'reading', 'one_side', 'side', 'seeds',
           'raws', 'mean', 'sd', 'forest', 'forest_raw', 'forest_view', 'excess', 'outcome', 'delta']


def rows_of(model, control, eval_, root):
    """The rows of one control: those of neural/<EVAL>/ for `index`."""
    d = N.OUT if control == 'index' else os.path.join(root, control)
    return N.read_rows(os.path.join(d, eval_, f'nn_{model}.jsonl'))


def read_control(model, control, eval_, pairs, root=NR.OUT):
    """{(view, net, fold): cell} of the scope's cells on one control: gated on its own unfiltered rows, then read."""
    rows = [r for r in rows_of(model, control, eval_, root) if r['net'] == 'forest' or (r['view'], r['net']) in pairs]
    lines = [l for l in G.cells(eval_, model, rows) if (l['view'], l['net']) in pairs]
    out = {}
    for c in SN.read_model(lines, rows):
        if c.get('reading', SN.MISSING) != SN.MISSING:
            c.update(excess=c['mean'] - c['forest'], side='below' if float(np.mean(c['raws'])) < 0.5 else 'above')
        out[(c['view'], c['net'], c['fold'])] = dict(c, control=control)
    return out


def outcome(index, common, interp):
    """(outcome, Δ or None) of one cell from its three controls (the rule at the top of this file)."""
    if index.get('reading') != SN.MORE:
        return NOT_ASKED, None
    if any(c['status'] == 'incomplete' or (c['status'] == 'gated' and c['reading'] == SN.MISSING) for c in (common, interp)):
        return SN.MISSING, None
    if any(c['status'] != 'gated' for c in (common, interp)):
        return NO_POWER, None
    delta = interp['excess'] - common['excess']
    if interp['reading'] != SN.MORE or interp['side'] != index['side']:
        return NOT_SEPARABLE, delta
    if common['reading'] == SN.MORE:
        return (NOT_RATE if common['side'] == index['side'] else ANOTHER), delta
    return (RATE if delta >= DELTA and index['sd'] < DELTA else NOT_RESOLVED), delta


def checks(model, control, eval_, root=NR.OUT):
    """(forest rows that equal a reference row, new forest rows) in the rows neural_rate.py wrote for a control."""
    rows = [r for r in N.read_rows(os.path.join(root, control, eval_, f'nn_{model}.jsonl')) if r['net'] == 'forest']
    return sum(r['reproduces'] is True for r in rows), sum(r['reproduces'] is None for r in rows)


def cell_text(c):
    if c['status'] != 'gated':
        return f"{c['status']}" + (f" ({c['why']})" if c['why'] else '')
    if c['reading'] == SN.MISSING:
        return SN.MISSING
    return (f"{SN.pct(c['mean'])} ± {SN.pct(c['sd'])} (raw {' / '.join(SN.pct(x) for x in c['raws'])}); forest "
            f"{SN.pct(c['forest'])} ({c['forest_view']}, raw {SN.pct(c['forest_raw'])}); {c['reading']}")


def cell_row(c, model, eval_, result, delta):
    row = {k: c.get(k, '') for k in COLUMNS}
    row.update(model=model, eval=eval_, outcome=result, delta='' if delta is None else repr(float(delta)),
               **{k: ' '.join(repr(float(x)) for x in c.get(k, [])) for k in ('seeds', 'raws')})
    return row


def main(model=MODEL, out=OUT, root=NR.OUT):
    table, lines, done = [], [], []
    for eval_, pairs in NR.scope(model).items():
        by = {control: read_control(model, control, eval_, pairs, root) for control in NR.CONTROLS}
        for key in by['index']:
            cells = [by[control][key] for control in NR.CONTROLS]
            result, delta = outcome(*cells)
            lines.append(f"| {eval_} | {key[2]} | {key[0]} | {key[1]} | " + ' | '.join(cell_text(c) for c in cells)
                         + f" | {'—' if delta is None else f'{100 * delta:+.1f}'} | {result} |")
            table += [cell_row(c, model, eval_, result, delta) for c in cells]
        done.append(f'| {eval_} | ' + ' | '.join('{} / {}'.format(*checks(model, control, eval_, root))
                                                 for control in NR.CONTROLS) + ' |')
    L = [f'# The {model}\'s networks with the sample rate taken out\n',
         'The cells of every view and network that has a cell reading more than the forest (neural_cells.tsv), on '
         'three streams: `index` (windows cut in sample index, the stored rows), `common_grid` (both units '
         'interpolated onto one grid: the rate is gone) and `interp_only` (the same smoothing, the rate gap kept). '
         'Per control: the seeds\' mean effective accuracy ± sd, their raw accuracy, the comparator forest fitted on '
         'the same windows, and the reading by the rule of summarize_neural.py; a cell is read only where the '
         'network has power on that control\'s unfiltered stream. Δ: excess over the forest on `interp_only` minus '
         'the excess on `common_grid`, in points. The outcome is the rule at the top of summarize_neural_rate.py, '
         'fixed before the first training. Rows: neural/rate/<control>/<eval>/.\n',
         '| evaluation | fold | view | net | ' + ' | '.join(NR.CONTROLS) + ' | Δ | outcome |', '|---|' + '---|' * (5 + len(NR.CONTROLS))]
    L += lines
    L += ['', '## Checks before the trainings\n',
          'Forest rows on the full training set that equal a stored row / forest rows with no stored row to '
          'equal (new). A row that differs stops the build, so none is counted here. `index`: the frozen reference '
          'rows, three feature sets; the resampled streams: rate_control\'s shape rows, where it ran the evaluation.\n',
          '| evaluation | ' + ' | '.join(NR.CONTROLS) + ' |', '|---|' + '---|' * len(NR.CONTROLS)] + done
    with open(out, 'w') as f:
        f.write('\n'.join(L).rstrip() + '\n')
    with open(os.path.join(os.path.dirname(os.path.abspath(out)), CELLS), 'w', newline='') as f:
        w = csv.DictWriter(f, COLUMNS, delimiter='\t', quoting=csv.QUOTE_NONE, lineterminator='\n')
        w.writeheader()
        w.writerows(table)
    return out


if __name__ == '__main__':  # pragma: no cover
    print(main(*sys.argv[1:2]))
