"""Persistence histogram: how long an erased two-wheeler stays gone.

Reviewer point: the erasure criterion ("any follow frame below threshold") needs
the persistence distribution. This reads the full-val two-wheeler run and plots,
over the victims the attack erased, how many clean follow key frames they stay
below the 0.4 reporting threshold -- in frames and in seconds (~0.5 s/key frame).

Style: project house style in ``reclat.figstyle`` (notebook config).

Run:  conda activate reclat && python scripts/plot_09_persistence.py [--run TS]
Output: results/figures/paper_figures/persistence_<ts>.{png,pdf}
"""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import matplotlib.pyplot as plt  # noqa: E402
from reclat.figstyle import PALETTE, apply, grid, save, tex  # noqa: E402
from reclat.paths import figure_path, table_path, timestamp  # noqa: E402

AUDIT, EXP = 'exp23_oracle_audit', 'paper_figures'   # audited oracle set (deterministic selection seed)
DT = 0.5   # seconds per key frame (2 Hz)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='20261125_022215')   # canonical 83-victim / 28-erased oracle audit
    run = ap.parse_args().run
    R = list(csv.DictReader(open(table_path(AUDIT, 'victims', run, 'csv'))))
    dur = [int(r['sel_frames']) for r in R if int(r['sel_erased']) > 0]
    c = Counter(dur)
    xs = list(range(1, 7))                      # max_age caps the identity at 7
    ys = [c.get(k, 0) for k in xs]

    apply()
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    ax.bar(xs, ys, 0.72, color=PALETTE['red_light'], edgecolor='black', linewidth=1.2, zorder=3)
    for x, y in zip(xs, ys):
        if y:
            ax.text(x, y + 0.18, str(y), ha='center', va='bottom', fontsize=7.5, zorder=4)
    ax.set_xticks(xs)
    ax.set_xticklabels([r'%d' % k + '\n' + r'(%.1fs)' % (k * DT) for k in xs])
    ax.set_xlabel(tex('Consecutive clean follow frames erased'), labelpad=4)
    ax.set_ylabel(tex('Number of erased two-wheelers'))
    ax.set_ylim(0, max(ys) + 1.4)
    grid(ax, axis='y')
    med = int(np.median(dur))
    fw = 'frame' if med == 1 else 'frames'
    ax.text(0.98, 0.95,
            r'median %d %s ($\sim$%.1fs), max %d ($\sim$%.1fs)' % (med, fw, med * DT, max(dur), max(dur) * DT),
            transform=ax.transAxes, ha='right', va='top', fontsize=7, color=PALETTE['grey'])
    save(fig, figure_path(EXP, 'persistence', timestamp(), 'pdf'))
    print(f'erased durations: {dict(sorted(c.items()))}')
    print(f'wrote persistence ({len(dur)} of {len(R)} two-wheelers erased)')


if __name__ == '__main__':
    main()
