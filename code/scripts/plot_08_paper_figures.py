"""Paper figures: class-specificity and the cross-model comparison.

Reads the three optimized-attack runs and renders the figures the paper needs:
  A. Erasure rate by class and confidence band (JDT3D): the class-specificity
     result, two-wheelers vs car vs pedestrian across the confidence range.
  B. JDT3D vs CenterPoint erased-after-attack, overall and in the 0.5-0.7 band:
     the architecture result.

Style is the project house style in ``reclat.figstyle`` (the notebook config:
LaTeX text, 9 pt, red/blue/grey palette, light grid, black mark edges, tight PDF).
Colours are colourblind-safe and every bar is directly labelled, so identity never
rests on colour alone.

Run:  conda activate reclat && python scripts/plot_08_paper_figures.py
Inputs (latest by default, or pass explicit run stamps):
  --twowheel  exp06 victims run with motorcycle+bicycle (default 20261016_173651)
  --carped    exp06 victims run with car+pedestrian     (default 20261016_233610)
  --center    exp07 victims run (CenterPoint)           (default 20261016_225217)
Output: results/figures/paper_figures/{class_specificity,model_comparison}_<ts>.{png,pdf}
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import matplotlib.pyplot as plt  # noqa: E402
from reclat.figstyle import PALETTE, apply, grid, save, tex  # noqa: E402
from reclat.paths import figure_path, table_path, timestamp  # noqa: E402

EXP6, EXP7, EXP = 'exp06_jdt3d_optimized_attack', 'exp07_centerpoint_optimized_attack', 'paper_figures'
RED, BLUE, GREY = PALETTE['red'], PALETTE['blue'], PALETTE['grey']   # two-wheeler / car / pedestrian
BANDS = [(r'$\leq$0.5', 0.0, 0.5), ('0.5--0.7', 0.5, 0.7), ('0.7--0.9', 0.7, 0.9), ('$>$0.9', 0.9, 1.01)]


def load(exp, run, erased_field, score_field='victim_clean_mean_score'):
    R = list(csv.DictReader(open(table_path(exp, 'victims', run, 'csv'))))
    for r in R:
        r['_score'] = float(r[score_field])
        r['_erased'] = int(r[erased_field]) > 0
    return R


def band_rate(rows, lo, hi):
    sub = [r for r in rows if lo <= r['_score'] < hi]
    return (100 * sum(r['_erased'] for r in sub) / len(sub), len(sub)) if sub else (None, 0)


def fig_class_specificity(tw, car, ped):
    classes = [('Motorcycle / bicycle', tw, RED), ('Car', car, BLUE), ('Pedestrian', ped, GREY)]
    x = np.arange(len(BANDS))
    w = 0.26
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    for k, (label, rows, col) in enumerate(classes):
        vals, ns = zip(*[band_rate(rows, lo, hi) for _, lo, hi in BANDS])
        xs = x + (k - 1) * w
        for xi, v in zip(xs, vals):
            if v is None:
                continue
            ax.bar(xi, v, w, color=col, edgecolor='black', linewidth=1.0, zorder=3)
            ax.text(xi, v + 1.8, f'{v:.0f}', ha='center', va='bottom', fontsize=7, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels([b[0] for b in BANDS])
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel(tex("Victim's clean tracking confidence"), labelpad=4)
    ax.set_ylabel(r'Erased after the attack ends (\%)')
    grid(ax, axis='y')
    handles = [Line2D([], [], marker='s', ls='', ms=6, color=c, label=tex(l)) for l, _, c in classes]
    leg = ax.legend(handles=handles, loc='upper right')
    leg.get_frame().set_linewidth(0.5)
    save(fig, figure_path(EXP, 'class_specificity', timestamp(), 'pdf'))
    print('wrote class_specificity (JDT3D by class x band)')


def fig_model_comparison(tw, center):
    groups = [('All two-wheelers', (tw, 0.0, 1.01), (center, 0.0, 1.01)),
              ('0.5--0.7 band', (tw, 0.5, 0.7), (center, 0.5, 0.7))]
    x = np.arange(len(groups))
    w = 0.34
    fig, ax = plt.subplots(figsize=(3.8, 2.9))
    for k, (col, lab, model) in enumerate([(RED, 'JDT3D (carried-query tracker)', 0),
                                           (BLUE, 'CenterPoint (track-by-detection)', 1)]):
        vals = []
        for _, jd, ce in groups:
            rows, lo, hi = (jd if model == 0 else ce)
            v, _ = band_rate(rows, lo, hi)
            vals.append(v or 0)
        xs = x + (k - 0.5) * w
        ax.bar(xs, vals, w, color=col, edgecolor='black', linewidth=1.0, zorder=3, label=tex(lab))
        for xi, v in zip(xs, vals):
            # a zero-height bar is invisible; mark the series at the baseline so it still reads
            if v == 0:
                ax.plot([xi - w / 2, xi + w / 2], [0, 0], color=col, lw=3.0,
                        solid_capstyle='butt', zorder=5)
            ax.text(xi, v + 1.5, (r'%d\%%' % round(v)), ha='center', va='bottom', fontsize=7.5, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels([tex(g[0]) for g in groups])
    ax.set_ylim(0, 80)
    ax.set_ylabel(r'Two-wheelers erased after attack (\%)')
    grid(ax, axis='y')
    leg = ax.legend(loc='upper left')
    leg.get_frame().set_linewidth(0.5)
    save(fig, figure_path(EXP, 'model_comparison', timestamp(), 'pdf'))
    print('wrote model_comparison (JDT3D vs CenterPoint)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--audit', default='20261020_015306')   # exp23 audited two-wheeler oracle set
    ap.add_argument('--twowheel', default='20261016_173651')
    ap.add_argument('--carped', default='20261016_233610')
    ap.add_argument('--center', default='20261016_225217')
    args = ap.parse_args()
    apply()
    # two-wheeler erasure comes from the audited oracle set (deterministic selection seed, 21/75)
    tw = load('exp23_oracle_audit', args.audit, 'sel_erased', 'clean_score')
    car = [r for r in load(EXP6, args.carped, 'best_frames_below_active') if r['victim_class'] == 'car']
    ped = [r for r in load(EXP6, args.carped, 'best_frames_below_active') if r['victim_class'] == 'pedestrian']
    center = load(EXP7, args.center, 'best_frames_lost')
    print(f'two-wheeler={len(tw)}  car={len(car)}  pedestrian={len(ped)}  centerpoint={len(center)}')
    fig_class_specificity(tw, car, ped)
    fig_model_comparison(tw, center)


if __name__ == '__main__':
    main()
