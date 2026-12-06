"""Aiming-error robustness figure (Paper 1, §Realizability).

Reads the exp_18 per-victim curve and plots the erasure rate vs decoy aiming-error
radius, for all sampled victims and conditioned on victims the attack erases at
perfect aim. House style: reclat.figstyle (the notebook config).

Run: conda activate reclat && python scripts/plot_11_aiming_error.py
Output: results/figures/paper_figures/aiming_error_<ts>.{pdf,png}
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import matplotlib.pyplot as plt  # noqa: E402
from reclat.figstyle import PALETTE, apply, grid, save  # noqa: E402
from reclat.paths import figure_path, timestamp  # noqa: E402

EXP = 'paper_figures'
OFFS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5]


def main():
    cdir = ROOT / 'results/tables/exp18_aiming_error'
    cfile = sorted(cdir.glob('curve_*.csv'))[-1]
    rows = list(csv.DictReader(open(cfile)))
    A = np.array([[float(r[f'off_{o}']) for o in OFFS] for r in rows])
    allm = A.mean(0)
    cond = A[A[:, 0] >= 1.0].mean(0)

    apply()
    fig, ax = plt.subplots(figsize=(4.2, 2.9))
    ax.plot(OFFS, cond, '-o', color=PALETTE['red'], ms=4, lw=1.6,
            label=r'victims erased at perfect aim (n=%d)' % int((A[:, 0] >= 1.0).sum()))
    ax.plot(OFFS, allm, '-s', color=PALETTE['blue'], ms=4, lw=1.6,
            label=r'all sampled victims (n=%d)' % len(rows))
    ax.axhline(0.5 * cond[0], color=PALETTE['grey'], lw=0.8, ls=(0, (3, 3)))
    # label placed just BELOW the dashed line on the left, where both curves sit
    # high and the region is empty -- avoids overlapping the data lines
    ax.text(0.02, 0.5 * cond[0] - 0.02, r'half of perfect-aim rate', fontsize=7,
            color=PALETTE['grey'], va='top')
    ax.set_xlabel(r'Decoy aiming error (m from intended placement)')
    ax.set_ylabel(r'Erasure rate')
    ax.set_ylim(0, 1.05)
    ax.set_xlim(-0.03, 1.55)
    grid(ax)
    leg = ax.legend(loc='lower left', fontsize=6.5)
    leg.get_frame().set_linewidth(0.5)
    save(fig, figure_path(EXP, 'aiming_error', timestamp(), 'pdf'))
    print(f'all: {np.round(allm,2)}  cond: {np.round(cond,2)}')
    print('wrote aiming_error figure')


if __name__ == '__main__':
    main()
