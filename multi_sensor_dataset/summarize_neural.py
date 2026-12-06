#!/usr/bin/env python3
"""
summarize_neural.py — the networks on the defended streams, read by a fixed rule → neural_summary.md

Reads the gate tables (neural/gate_table_phase<N>.tsv, neural_gates.py) and the defended rows of
neural/<EVAL>/nn_<MODEL>.jsonl (neural_adversary.py). A table is read only if it is committed, as committed, and to
the byte what the unfiltered rows give; a defended network row outside the table's gated cells stops the summary.

One defended cell is a network, a view and a fold (three seeds), read against its comparator forest on the same
stream (shape against shape; both against the better of level and both), fitted on the same fit windows:
* `holds`: every seed's effective accuracy is within the band (≤ 56 %);
* `reads more`: the seeds sit on one side of 50 % raw, and their mean effective accuracy is above 56 % and more than
  5 points above the forest;
* `both sides`: a seed above 56 % and the seeds not all on one side of 50 % raw. No mean is read;
* `numbers`: anything else (a seed above the band, no excess over the forest): reported, no reading;
* `collapsed`: a seed predicts one unit only (`recall < 0.05`). Not a reading: the cell is reported, not counted;
* `not trained`: gated, and its three seeds or its forest rows are not there yet.

One model, over its cells with power (the others are not trained, and the model stays where the forest put it):
* `network reads more`: one network and view reads more in both folds of `identity`, or on `primary` and `primary04`
  both, with power in each of those folds. On a chip-paced model (RATE) the verdict carries "rate: common-grid
  rerun first": the excess is not called the chip's before that rerun;
* `holds against the network too`: every cell with power holds. Said for those folds only, which the table names;
* `numbers`: anything else; `no power`: no cell gated; `incomplete`: a gated cell is not trained yet.
The vote over the network's per-window predictions (majority, M = 16 and 64) is printed beside the seeds' raw
accuracy and enters no verdict.

Usage:  python summarize_neural.py
Output: neural_summary.md, and beside it neural_cells.tsv: the same cells for a program to read (every line of the
        gate tables, the gated ones with their reading and their numbers unrounded).
"""
import os
import sys
import csv
import subprocess
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import neural_adversary as N                 # noqa: E402
import neural_gates as G                     # noqa: E402

OUT = os.path.join(HERE, 'neural_summary.md')
TITLES = {'identity': 's01 ↔ s02 (leave-one-session-out)', 'primary': 'train s01 + s02, test s03',
          'primary04': 'train s01 + s02, test s04 (hot hours left out)'}
RATE = ['MSA311', 'ENS160', 'LTR390']        # chip-paced: an excess is rerun on rate_control's common grid first
ONE_STEP = ['VCNL4040', 'MLX90393', 'LIS3MDL']   # step-sensitive: 16σ is one point of a range, so no model verdict
CRITERIA = {'both folds of identity': [('identity', f) for f in N.S.MODES['identity']['test']],
            'primary and primary04': [(e, f) for e in N.SWAPPED for f in N.S.MODES[e]['test']]}
HOLDS, MORE, NUMBERS, SIDES, COLLAPSED, MISSING = 'holds', 'reads more', 'numbers', 'both sides', 'collapsed', 'not trained'
RERUN = ' (rate: common-grid rerun first)'       # on a RATE model an excess is not the chip's before that rerun
CELLS = 'neural_cells.tsv'                       # written beside the summary
CELL_COLUMNS = ['eval', 'model', 'view', 'net', 'fold', 'status', 'why', 'model_verdict', 'reading', 'clean', 'one_side',
                'seeds', 'raws', 'mean', 'sd', 'last', 'forest', 'forest_raw', 'forest_view']


def committed(path):
    """In history, and as committed: the table the defended runner trained on."""
    d, name = os.path.split(os.path.abspath(path))
    return all(subprocess.run(['git', '-C', d, *a, name], capture_output=True).returncode == 0
               for a in (('ls-files', '--error-unmatch'), ('diff', '--quiet', 'HEAD', '--')))


def load_table(phase, root=N.OUT):
    """The lines of the phase's gate table; None if it is not written yet."""
    path = os.path.join(root, f'gate_table_phase{phase}.tsv')
    if not os.path.exists(path):
        return None
    if not (committed(path) and G.check(path, phase, root)):
        raise SystemExit(f'{path}: not committed, or not what the unfiltered rows give. Nothing is read.')
    with open(path, newline='') as f:
        return list(csv.DictReader(f, delimiter='\t', quoting=csv.QUOTE_NONE))


def read_cell(rows, ref):
    """The reading of one defended cell: its three seeds' rows against the comparator forest row `ref`."""
    rows = sorted(rows, key=lambda r: r['seed'])
    eff = [r['eff'] for r in rows]
    one_side = all(r['acc'] > 0.5 for r in rows) or all(r['acc'] < 0.5 for r in rows)      # exactly 50 % is on neither
    mean = float(np.mean(eff))
    if any(r['collapsed'] for r in rows):
        reading = COLLAPSED
    elif max(eff) <= N.POWER_FLOOR:
        reading = HOLDS
    elif not one_side:
        reading = SIDES
    else:
        reading = MORE if mean > max(N.POWER_FLOOR, ref['eff'] + N.POWER_GAP) else NUMBERS
    return dict(reading=reading, seeds=eff, raws=[r['acc'] for r in rows], one_side=one_side, mean=mean,
                sd=float(np.std(eff)), last=float(np.mean([r['last_eff'] for r in rows])), forest=float(ref['eff']),
                forest_raw=float(ref['acc']), forest_view=ref['view'], chance=rows[0]['chance'],
                votes={M: [r.get(f'vote_major_{M}') for r in rows] for M in N.M_VOTE},
                forest_votes={M: [ref.get(f'vote_major_{M}')] for M in N.M_VOTE})


def read_model(lines, rows):
    """The cells of one model on one evaluation: its gate lines, each gated one with its defended reading."""
    forest, nets = {}, {}
    for r in rows:
        if r['stream'] != 'defended' or r['control']:
            continue
        if r['net'] == 'forest':
            forest[(r['view'], r['fold'])] = r
        else:
            nets.setdefault((r['view'], r['net'], r['fold']), []).append(r)
    gated = {(l['view'], l['net'], l['fold']) for l in lines if l['status'] == 'gated'}
    stray = sorted(k for k in nets if k not in gated)
    if stray:
        raise SystemExit(f"{lines[0]['model']} on {lines[0]['eval']}: defended rows outside the gated cells: {stray}. "
                         'Nothing is read.')
    out = []
    for l in lines:
        c = {k: l[k] for k in ('eval', 'model', 'view', 'net', 'fold', 'status', 'why')}
        if l['status'] == 'gated':
            rs = nets.get((l['view'], l['net'], l['fold']), [])
            seeds = [r['seed'] for r in rs]
            there = len(seeds) == len(set(seeds)) == N.N_SEEDS and all((fs, l['fold']) in forest for fs in N.FEATSETS)
            c['clean'] = float(l['eff'])
            c.update(read_cell(rs, N.comparator(forest, l['view'], l['fold'])) if there else dict(reading=MISSING))
        out.append(c)
    return out


def verdict(cells):
    """(verdict, what it rests on) of one model over all its cells."""
    gated = [c for c in cells if c['status'] == 'gated']
    if not gated:
        return ('refused', 'identity check') if all(c['status'] == 'refused' for c in cells) else ('no power', '')
    missing = sum(c['reading'] == MISSING for c in gated)
    if missing:
        return 'incomplete', f'{missing} of {len(gated)} gated cells not trained'
    tally = ', '.join(f'{n} {r}' for r, n in sorted(Counter(c['reading'] for c in gated).items()))
    if gated[0]['model'] in ONE_STEP:
        return 'one step', tally
    more = {(c['eval'], c['fold'], c['view'], c['net']) for c in gated if c['reading'] == MORE}
    met = [f'{net} {view}, {name}' for name, folds in CRITERIA.items() for view in N.VIEWS for net in N.NETS
           if all((e, f, view, net) in more for e, f in folds)]
    if met:
        return 'network reads more' + (RERUN if gated[0]['model'] in RATE else ''), '; '.join(met)
    return ('holds against the network too' if all(c['reading'] == HOLDS for c in gated) else 'numbers'), tally


def pct(x):
    return f'{100 * x:.1f}'


def vote_text(values):
    """Mean effective accuracy of the votes; the raw mean in brackets when it is below 50 %."""
    if any(v is None for v in values):
        return '—'
    raw = float(np.mean(values))
    return pct(float(np.mean([max(v, 1 - v) for v in values]))) + (f' (raw {pct(raw)})' if raw < 0.5 else '')


def power_text(cells):
    """The folds with power, each with its number of gated cells."""
    n = Counter((c['eval'], c['fold']) for c in cells if c['status'] == 'gated')
    return ', '.join(f'{e} {f} ({k})' for (e, f), k in n.items()) or '—'


def gate_text(cells):
    """`gated/all` of one model on one evaluation, with what failed elsewhere."""
    if not cells:
        return '—'
    why = Counter(c['why'] for c in cells if c['status'] != 'gated')
    return f"{sum(c['status'] == 'gated' for c in cells)}/{len(cells)}" + ''.join(f'; {n} {w}' for w, n in sorted(why.items()))


def cell_line(c):
    mean = f"{pct(c['mean'])} ± {pct(c['sd'])}" if c['one_side'] else '—'
    return (f"| {c['model']} | {c['fold']} | {c['view']} | {c['net']} | {pct(c['clean'])} | "
            f"{' / '.join(pct(x) for x in c['seeds'])} | {mean} | {' / '.join(pct(x) for x in c['raws'])} | {pct(c['last'])} | "
            f"{pct(c['forest'])} ({c['forest_view']}, raw {pct(c['forest_raw'])}) | "
            + ' | '.join(vote_text(c[k][M]) for k in ('votes', 'forest_votes') for M in N.M_VOTE)
            + f" | {c['reading']}{RERUN if c['reading'] == MORE and c['model'] in RATE else ''} |")


def cell_row(c, model_verdict):
    """One gate line as a row of the cell table: fractions, unrounded; the seeds' lists joined by a space; empty
    where nothing was read (a cell without power, or not trained yet)."""
    row = {k: c.get(k, '') for k in CELL_COLUMNS}
    row.update(model_verdict=model_verdict, **{k: ' '.join(repr(float(x)) for x in c.get(k, [])) for k in ('seeds', 'raws')})
    return row


def write_cells(cells, verdicts, path):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, CELL_COLUMNS, delimiter='\t', quoting=csv.QUOTE_NONE, lineterminator='\n')
        w.writeheader()
        w.writerows(cell_row(c, verdicts[c['model']][0]) for c in cells)
    return path


def main(out=OUT, root=N.OUT):
    cells, unwritten = [], []
    for phase in sorted(G.PHASES):
        lines = load_table(phase, root)
        if lines is None:
            unwritten.append(phase)
            continue
        groups = {}
        for l in lines:
            groups.setdefault((l['eval'], l['model']), []).append(l)
        for (eval_, model), ls in groups.items():
            cells += read_model(ls, N.read_rows(os.path.join(root, eval_, f'nn_{model}.jsonl')))
    models = list(dict.fromkeys(c['model'] for c in cells))
    of = {m: [c for c in cells if c['model'] == m] for m in models}
    verdicts = {m: verdict(of[m]) for m in models}
    L = ['# The neural adversary on the defended streams\n',
         'A 1-D CNN and a 1-D ResNet on the raw windows, three seeds, 6,000 updates, the state of lowest validation '
         'loss; two views (`shape`: the demeaned window, `both`: shape and level channels). A defended cell is trained '
         'and read only where the same network and fold has power on the unfiltered stream (the gate table, '
         'neural/gate_table_phase<N>.tsv). Effective accuracy %, per window, on the held-out fold; the forest is the '
         'same stream\'s, fitted on the same fit windows. The reading of a cell and the verdict of a model are the '
         'rules at the top of summarize_neural.py, fixed before the first defended cell was trained. '
         'Rows: neural/<eval>/nn_<MODEL>.jsonl.\n']
    if unwritten:
        L.append('Gate table not written yet: phase ' + ', '.join(str(p) for p in unwritten) + '.\n')
    L += ['## Verdicts\n']
    L += [f'- {n} {v}' for v, n in sorted(Counter(v for v, _ in verdicts.values()).items())]
    L += ['', '| model | verdict | rests on | folds with power (gated cells) |', '|---|---|---|---|']
    L += [f'| {m} | {verdicts[m][0]} | {verdicts[m][1] or "—"} | {power_text(of[m])} |' for m in models]
    L += ['', '## Gates: defended cells with power, of each model\'s cells\n',
          '| model | ' + ' | '.join(N.EVALS) + ' |', '|---|' + '---|' * len(N.EVALS)]
    L += [f'| {m} | ' + ' | '.join(gate_text([c for c in of[m] if c['eval'] == e]) for e in N.EVALS) + ' |' for m in models]
    L += ['', '## Defended cells with power\n',
          'Seeds: effective accuracy per seed; raw: their raw accuracy (after the swap, below 50 follows the slot). '
          'The mean is read only when the seeds sit on one side. Votes: majority over M windows, mean over seeds, '
          'beside the forest\'s.\n']
    for e in N.EVALS:
        read = [c for c in cells if c['eval'] == e and c.get('reading', MISSING) != MISSING]
        if read:
            L += [f'### {TITLES[e]}\n',
                  '| model | fold | view | net | unfiltered | seeds | mean ± sd | raw | last state | forest | '
                  + ' | '.join(f'{who} M={M}' for who in ('vote', 'forest vote') for M in N.M_VOTE) + ' | reading |',
                  '|---|' + '---|' * (10 + 2 * len(N.M_VOTE))] + [cell_line(c) for c in read] + ['']
    with open(out, 'w') as f:
        f.write('\n'.join(L).rstrip() + '\n')
    write_cells(cells, verdicts, os.path.join(os.path.dirname(os.path.abspath(out)), CELLS))
    return out


if __name__ == '__main__':  # pragma: no cover
    print(main())
