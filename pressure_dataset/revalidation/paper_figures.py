#!/usr/bin/env python3
"""
paper_figures.py: figures built from the result files in this folder

  fig_persistent_observer   the σ/√M construction vs the valid feature-averaging attack  (dp_reversal_audit.csv)
  fig_dT_leakfree           Δ_T axis, published extractor vs flat-window guard, 3 sensors  (<sensor>_dT_fixed.jsonl)
  fig_heatmaps_fixed        BMP280 full leak-free grid, standalone and hybrid              (BMP280_full_fixed.jsonl)
  fig_pareto_fixed          privacy–utility plane, leak-free hybrid grid, 3 sensors         (<sensor>_full_fixed.jsonl)
  fig_calibration           level-aware adversary under defence-side calibration           (<sensor>_calibrated.jsonl)

Style: IEEE column widths, PDF + PNG output.
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
RES = HERE
S1, S2, S3, S4 = '#2a78d6', '#eb6834', '#1baf7a', '#8e44ad'
INK, INK2, MUTED = '#0b0b0b', '#52514e', '#898781'
GRID, AXIS = '#e1e0d9', '#c3c2b7'
COL_W = 3.45
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'], 'font.size': 7.5,
    'axes.labelsize': 7.5, 'axes.titlesize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 6.8, 'axes.edgecolor': AXIS, 'axes.linewidth': 0.6,
    'axes.labelcolor': INK2, 'text.color': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
    'grid.color': GRID, 'grid.linewidth': 0.5, 'legend.frameon': False, 'figure.dpi': 200,
    'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02, 'pdf.fonttype': 42,
})
PCT = FuncFormatter(lambda v, _: f'{v:.0f}')
SENSORS = [('BMP280', S1), ('MS5607', S2), ('LPS22HB', S3)]


def tidy(ax, grid_axis='y'):
    ax.grid(True, axis=grid_axis, zorder=0); ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def chance(ax, label=True):
    ax.axhline(50, color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
    if label:
        ax.text(0.995, 50, ' chance ', transform=ax.get_yaxis_transform(), ha='right', va='bottom', fontsize=6.3, color=MUTED)


def save(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(HERE, f'{name}.{ext}'))
    plt.close(fig); print('  wrote', name)


def jl(path):
    return pd.DataFrame([json.loads(l) for l in open(path)]) if os.path.exists(path) else pd.DataFrame()


# 1. persistent observer
def fig_persistent_observer():
    d = pd.read_csv(os.path.join(RES, 'dp_reversal_audit.csv'))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(COL_W, 3.3), gridspec_kw=dict(hspace=0.62))
    # top: the σ/√M construction
    t = d[d.attack == 'T_published_mechanism']
    for name, col, lab in [('gauss_eps0.2', S2, 'Gaussian ε=0.2'), ('laplace_eps0.2', S4, 'Laplace ε=0.2'), ('gauss_eps1.0', MUTED, 'Gaussian ε=1.0')]:
        g = t[t.defense == name].sort_values('M')
        a1.plot(g.M, 100 * g.eff_lso_mean, color=col, lw=1.4, marker='o', ms=2.8, mew=0, label=lab, zorder=3)
    clean = d[(d.attack == 'B_feature_avg_random') & (d.defense == 'clean') & (d.M == 1)].acc_pooled.iloc[0] * 100
    a1.axhline(clean, color=INK2, lw=0.7, ls=':', zorder=1)
    a1.text(1.15, clean + 1.5, 'clean data, per window', fontsize=6.2, color=INK2)
    chance(a1, label=False)
    a1.set_xscale('log'); a1.set_xlim(0.8, 6000); a1.set_ylim(45, 100)
    a1.set_xlabel('Fresh noise draws averaged on one window, $M$'); a1.set_ylabel('Effective acc. (%)')
    a1.set_title('(a) the σ/√M construction of earlier work', fontsize=7.2, color=INK2, pad=3, loc='left')
    a1.yaxis.set_major_formatter(PCT); tidy(a1)
    a1.legend(loc='center left', bbox_to_anchor=(1.01, 0.5), handlelength=1.2, borderaxespad=0.0)
    # bottom: the valid attack, scattered groups
    b = d[d.attack == 'B_feature_avg_random']
    for name, col, lab in [('clean', INK2, 'no defence'), ('gauss_eps0.2', S2, 'Gaussian ε=0.2'),
                           ('gauss_utilmatched', S4, 'Gaussian at the\nMAE of WNN+QT'), ('hybrid_0.25_3.0', S1, 'WNN+QT')]:
        g = b[(b.defense == name) & (b.M <= 64)].sort_values('M')
        y = 100 * g.acc_pooled; e = 100 * g.ci95_halfwidth
        a2.fill_between(g.M, y - e, y + e, color=col, alpha=0.13, lw=0, zorder=2)
        a2.plot(g.M, y, color=col, lw=1.5, marker='o', ms=2.8, mew=0, label=lab, zorder=3)
    chance(a2)
    a2.set_xscale('log', base=2); a2.set_xticks([1, 2, 4, 8, 16, 32, 64]); a2.set_xticklabels(['1', '2', '4', '8', '16', '32', '64'])
    a2.set_xlim(0.85, 80); a2.set_ylim(45, 100)
    a2.set_xlabel('Distinct windows averaged in feature space, $M$'); a2.set_ylabel('Effective acc. (%)')
    a2.set_title('(b) persistent observer, noise-trained RF, leave-session-out', fontsize=7.2, color=INK2, pad=3, loc='left')
    a2.yaxis.set_major_formatter(PCT); tidy(a2)
    a2.legend(loc='center left', bbox_to_anchor=(1.01, 0.5), handlelength=1.2, borderaxespad=0.0)
    save(fig, 'fig_persistent_observer')


# 2. Δ_T axis, published vs guarded
def fig_dT_leakfree():
    fig, axes = plt.subplots(1, 3, figsize=(COL_W * 2.08, 1.9), sharey=False)
    for ax, (s, col) in zip(axes, SENSORS):
        d = jl(os.path.join(RES, f'{s}_dT_fixed.jsonl'))
        d = d[d.defense_type == 'wnn_hybrid'].sort_values('temp_step')
        pub = 100 * np.maximum(d.acc_seed_mean_published, 1 - d.acc_seed_mean_published)
        fix = 100 * np.maximum(d.acc_seed_mean_fixed, 1 - d.acc_seed_mean_fixed)
        ax.plot(d.temp_step, pub, color=MUTED, lw=1.1, marker='o', ms=2.2, mew=0, label='published extractor', zorder=2)
        ax.fill_between(d.temp_step, fix - 100 * d.acc_seed_std_fixed, fix + 100 * d.acc_seed_std_fixed, color=col, alpha=0.18, lw=0)
        ax.plot(d.temp_step, fix, color=col, lw=1.6, marker='o', ms=2.4, mew=0, label='constant windows zeroed', zorder=3)
        ax.axvline(0.25, color=GRID, lw=0.8, zorder=0)
        chance(ax, label=False)
        ax.set_title(s, fontsize=7.5, color=INK2, pad=3)
        ax.set_xlabel('$\\Delta_T$ (°C)'); ax.set_xlim(0.03, 0.37)
        lo = min(48, fix.min() - 2); ax.set_ylim(lo, max(pub.max(), fix.max()) + 3)
        ax.yaxis.set_major_formatter(PCT); tidy(ax)
    axes[0].set_ylabel('Effective RF accuracy (%)')
    axes[0].legend(loc='upper right', handlelength=1.2, borderaxespad=0.2)
    save(fig, 'fig_dT_leakfree')


# 3. full leak-free grid heatmaps (BMP280)
def fig_heatmaps_fixed():
    d = jl(os.path.join(RES, 'BMP280_full_fixed.jsonl'))
    if d.empty:
        fig, ax = plt.subplots(figsize=(COL_W, 1.2)); ax.axis('off')
        ax.text(0.5, 0.5, 'fig_heatmaps_fixed: BMP280_full_fixed.jsonl not found', ha='center', va='center', fontsize=7, color=MUTED)
        save(fig, 'fig_heatmaps_fixed'); print('  (placeholder: BMP280_full_fixed.jsonl not found)'); return
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 2.2), sharey=True)
    vmin, vmax = 50, 85
    for ax, (dt_, title) in zip(axes, [('standalone', 'Standalone QT'), ('wnn_hybrid', 'WNN+QT')]):
        g = d[d.defense_type == dt_]
        g = g.assign(eff=100 * np.maximum(g.acc_seed_mean, 1 - g.acc_seed_mean))
        piv = g.pivot(index='temp_step', columns='press_step', values='eff').sort_index().sort_index(axis=1)
        im = ax.imshow(piv.values, origin='lower', aspect='auto', cmap='viridis_r', vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(piv.columns))); ax.set_xticklabels([f'{c:g}' for c in piv.columns], rotation=90, fontsize=5.5)
        ax.set_yticks(range(len(piv.index))); ax.set_yticklabels([f'{r:g}' for r in piv.index], fontsize=5.5)
        ax.set_title(f'{title} ({len(g)}/224 cells)' if len(g) < 224 else title, fontsize=7.2, color=INK2, pad=3)
        ax.set_xlabel('$\\Delta_P$ (Pa)')
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel('$\\Delta_T$ (°C)')
    cb = fig.colorbar(im, ax=axes, fraction=0.035, pad=0.02); cb.set_label('Effective RF accuracy (%)', fontsize=6.8); cb.ax.tick_params(labelsize=6)
    save(fig, 'fig_heatmaps_fixed')


# 4. Pareto plane, leak-free
def _frontier(df, x, y):
    d = df.sort_values(x); keep, best = [], np.inf
    for _, r in d.iterrows():
        if r[y] < best - 1e-12:
            keep.append(r); best = r[y]
    return pd.DataFrame(keep)


def fig_pareto_fixed():
    fig, ax = plt.subplots(figsize=(COL_W, 2.4))
    any_ = False
    for s, col in SENSORS:
        d = jl(os.path.join(RES, f'{s}_full_fixed.jsonl'))
        src = 'full grid'
        if d.empty or len(d[d.defense_type == 'wnn_hybrid']) < 224:
            d = jl(os.path.join(RES, f'{s}_2d_fixed.jsonl')); src = 'reduced grid'
            if d.empty:
                continue
        d = d[d.defense_type == 'wnn_hybrid'].copy()
        d['eff'] = 100 * np.maximum(d.acc_seed_mean, 1 - d.acc_seed_mean)
        ax.scatter(d.temp_mae, d.eff, s=5, color=col, alpha=0.2, linewidths=0, zorder=2)
        f = _frontier(d, 'temp_mae', 'eff')
        ax.plot(f.temp_mae, f.eff, color=col, lw=1.5, zorder=3, label=f'{s} ({src})' if src != 'full grid' else s)
        any_ = True
    if not any_:
        plt.close(fig); print('  fig_pareto_fixed: no grid data — skipped'); return
    chance(ax)
    ax.set_xlabel('Temperature utility loss, MAE (°C)'); ax.set_ylabel('Effective RF accuracy (%)')
    ax.set_ylim(47, 100); ax.yaxis.set_major_formatter(PCT); tidy(ax, 'both')
    ax.legend(loc='upper right', handlelength=1.4, borderaxespad=0.3)
    save(fig, 'fig_pareto_fixed')


# 5. calibration
CFG_ORDER = ['clean', 'qt_0.25', 'hyb_0.25', 'hyb_0.35', 'hyb_0.50', 'hyb_1.00']
CFG_LABEL = ['none', 'QT\n0.25', 'H\n0.25', 'H\n0.35', 'H\n0.50', 'H\n1.00']


def fig_calibration():
    avail = [(s, col) for s, col in SENSORS if os.path.exists(os.path.join(RES, f'{s}_calibrated.jsonl'))]
    if not avail:
        print('  fig_calibration: no calibrated results yet — skipped'); return
    fig, axes = plt.subplots(1, len(avail), figsize=(COL_W * (0.72 * len(avail) + 0.3), 2.1), sharey=True, squeeze=False)
    axes = axes[0]
    series = [('none', MUTED, 'no calibration', '-'), ('offset', S1, 'offset (one-time)', '-'),
              ('linear', S3, 'offset + gain', '-'), ('session_start', S2, 'recalibrated per session', '-')]
    for ax, (s, _) in zip(axes, avail):
        d = pd.read_json(os.path.join(RES, f'{s}_calibrated.jsonl'), lines=True)
        pw = d[(d.attack == 'per_window') & (d.featset == 'both')]
        x = np.arange(len(CFG_ORDER))
        for cal, col, lab, ls in series:
            ys = []
            for cfg in CFG_ORDER:
                g = pw[(pw.config == cfg) & (pw.calib == cal)]
                ys.append(100 * np.mean(np.maximum(g.acc, 1 - g.acc)) if len(g) else np.nan)
            ax.plot(x, ys, color=col, lw=1.4, ls=ls, marker='o', ms=2.8, mew=0, label=lab, zorder=3)
        # shape-only adversary (leak-free) for reference
        sh = d[(d.attack == 'per_window') & (d.featset == 'shape') & (d.calib == 'none')]
        ys = [100 * np.mean(np.maximum(sh[sh.config == c].acc, 1 - sh[sh.config == c].acc)) if len(sh[sh.config == c]) else np.nan for c in CFG_ORDER]
        ax.plot(x, ys, color=INK2, lw=0.9, ls=(0, (3, 2)), marker='s', ms=2.2, mew=0, label='shape features only', zorder=2)
        # persistent observer M=64, offset calibration — only where there are >= 3 sessions
        # (with two, the calibrated residual is antisymmetric between folds by construction)
        pe = d[(d.attack == 'persist') & (d.featset == 'both') & (d.calib == 'offset') & (d.M == 64)]
        if d.fold.nunique() >= 3:
            ys = [100 * np.mean(np.maximum(pe[pe.config == c].acc, 1 - pe[pe.config == c].acc)) if len(pe[pe.config == c]) else np.nan for c in CFG_ORDER]
            ax.plot(x, ys, color=S1, lw=1.0, ls=(0, (1, 1.5)), marker='^', ms=2.8, mew=0, label='offset, observer M=64', zorder=2)
        else:
            ax.text(0.03, 0.04, 'observer omitted: 2 sessions', transform=ax.transAxes, fontsize=5.8, color=MUTED)
        chance(ax, label=False)
        ax.set_xticks(x); ax.set_xticklabels(CFG_LABEL, fontsize=6)
        ax.set_title(s, fontsize=7.5, color=INK2, pad=3); ax.set_ylim(45, 100); tidy(ax)
    axes[0].set_ylabel('Effective RF accuracy (%)'); axes[0].yaxis.set_major_formatter(PCT)
    axes[0].legend(loc='upper right', handlelength=1.3, borderaxespad=0.2, fontsize=6)
    save(fig, 'fig_calibration')


if __name__ == '__main__':
    print('Building figures...')
    fig_persistent_observer(); fig_dT_leakfree(); fig_heatmaps_fixed(); fig_pareto_fixed(); fig_calibration()
    print('Done.')
