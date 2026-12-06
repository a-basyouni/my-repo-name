"""Attacker-effort dose-response figure (Paper 1, Realizability).

Reads the exp_19 summary and plots erasure rate vs attacker effort along the three
knobs (attack duration K, injected-point budget, decoy size), each expressed as a
multiple of the realistic baseline (K=10 sweeps, p90 real-car point budget, car
box). The message: no axis beats the realistic baseline - the attack is effort
saturated, so the headline uses a near-optimal, realistic setting rather than a
restrained one. House style: reclat.figstyle.

Run: conda activate reclat && python scripts/plot_12_effort_sweep.py
Output: results/figures/paper_figures/effort_sweep_<ts>.{pdf,png}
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
    sdir = ROOT / 'results/tables/exp19_effort_sweep'
    summ = json.load(open(sorted(sdir.glob('summary_*.json'))[-1]))
    dr = summ['dose_response']
    base_rate = summ['baseline']['erasure_rate']

    # each axis -> (relative effort vs baseline, erasure rate)
    K = {float(k): v for k, v in dr['K'].items()}
    B = {float(k): v for k, v in dr['budget'].items()}
    S = {float(k): v for k, v in dr['size'].items()}
    kx = sorted(K);  ky = [K[k]['erasure_rate'] for k in kx]
    bx = sorted(B);  by = [B[k]['erasure_rate'] for k in bx]
    sx = sorted(S);  sy = [S[k]['erasure_rate'] for k in sx]
    kx = [k / 10.0 for k in kx]                      # K relative to baseline K=10

    apply()
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    ax.axvline(1.0, color=PALETTE['grey'], lw=0.9, ls=(0, (3, 3)), zorder=1)
    ax.text(1.03, 0.02, r'realistic baseline', fontsize=6.5, color=PALETTE['grey'], rotation=90,
            va='bottom', ha='left')
    ax.axhline(base_rate, color=PALETTE['grey'], lw=0.7, ls=(0, (1, 2)), zorder=1)
    ax.plot(kx, ky, '-o', color=PALETTE['red'], ms=4, lw=1.6, label=r'attack duration $K$')
    ax.plot(bx, by, '-s', color=PALETTE['blue'], ms=4, lw=1.6, label=r'injected points')
    ax.plot(sx, sy, '-^', color=PALETTE['green'], ms=4, lw=1.6, label=r'decoy size')
    ax.set_xscale('log', base=2)
    ax.set_xticks([0.5, 1, 2, 4, 8])
    ax.set_xticklabels([r'0.5', r'1', r'2', r'4', r'8'])
    ax.set_xlabel(r'Attacker effort ($\times$ realistic baseline)')
    ax.set_ylabel(r'Erasure rate')
    ax.set_ylim(0, 0.33)
    grid(ax)
    leg = ax.legend(loc='upper left', fontsize=6.5)
    leg.get_frame().set_linewidth(0.5)
    save(fig, figure_path('paper_figures', 'effort_sweep', timestamp(), 'pdf'))
    print('K:', [round(y, 3) for y in ky])
    print('budget:', [round(y, 3) for y in by])
    print('size:', [round(y, 3) for y in sy])
    print('wrote effort_sweep figure')


if __name__ == '__main__':
    main()
