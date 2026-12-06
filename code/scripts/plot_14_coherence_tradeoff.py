"""Coherence trade-off figure (Paper 1, Defense): erasure vs temporal-detector inconsistency across
the decoy's coherence level. The real-car floor marks where the decoy becomes indistinguishable
from a real vehicle; every potent configuration sits to its right (detectable), and the below-floor
region (left of the floor) holds only gutted attacks -- no sweet spot. House style: reclat.figstyle.

Run: conda activate reclat && python scripts/plot_14_coherence_tradeoff.py
Output: results/figures/paper_figures/coherence_tradeoff_<ts>.{pdf,png}
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import matplotlib.pyplot as plt  # noqa: E402
from reclat.figstyle import PALETTE, apply, grid, save  # noqa: E402
from reclat.paths import figure_path, timestamp  # noqa: E402


def main():
    sdir = ROOT / 'results/tables/exp29_coherence_sweep'
    summ = json.load(open(sorted(sdir.glob('summary_*.json'))[-1]))
    f27 = ROOT / 'results/tables/exp27_real_appearance'
    floor = json.load(open(sorted(f27.glob('summary_*.json'))[-1]))['persisting']['inconsistency_mean']  # current pool
    cs = summ['coherence_levels']
    inc = [summ['curve'][str(c)]['persistence_inconsistency'] for c in cs]
    er = [summ['curve'][str(c)]['erasure_rate'] for c in cs]

    apply()
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    # undetectable region (left of the floor): shade lightly
    ax.axvspan(-0.02, floor, color=PALETTE['green'], alpha=0.08, zorder=0)
    ax.axvline(floor, color=PALETTE['green'], lw=1.0, ls=(0, (4, 3)), zorder=1)
    ax.text(floor + 0.004, 0.62, r'real-car floor', color=PALETTE['green'], fontsize=6.5, rotation=90, va='top')
    ax.text(-0.015, 0.68, 'below\nreal-car floor', color=PALETTE['green'], fontsize=6.5,
            va='top', linespacing=0.95)
    ax.text(0.20, 0.66, r'detectable', color=PALETTE['grey'], fontsize=7)
    # trade-off curve (ordered by coherence)
    ax.plot(inc, er, '-', color=PALETTE['grey'], lw=1.0, zorder=2)
    ax.scatter(inc, er, c=PALETTE['red'], s=28, zorder=3, edgecolor='black', linewidth=0.5)
    for c, x, y in zip(cs, inc, er):
        ax.annotate(f'$c{{=}}{c}$', (x, y), textcoords='offset points', xytext=(5, 4), fontsize=6.0)
    ax.set_xlabel(r'Temporal-detector inconsistency')
    ax.set_ylabel(r'Erasure rate')
    ax.set_xlim(-0.02, 0.34)
    ax.set_ylim(0, 0.72)
    grid(ax)
    save(fig, figure_path('paper_figures', 'coherence_tradeoff', timestamp(), 'pdf'))
    print('inc:', inc, 'er:', er, 'floor:', floor)
    print('wrote coherence_tradeoff figure')


if __name__ == '__main__':
    main()
