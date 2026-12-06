"""Correlates of the vulnerable band, and sensitivity to the reporting threshold tau.

Reviewer questions: what governs victim confidence / erasability (range, etc.),
and how does residual risk depend on tau? Both are computable from the existing
per-victim tables (we recorded each victim's clean confidence, range, and the
lowest score reached after the attack). No new run.

Correlates: erasure rate and clean confidence by range bin (two-wheelers and all
classes), with the confidence-range correlation.
tau-sensitivity: a victim is "erasable at threshold tau'" if its post-attack min
score falls below tau'. We report the erasure rate for tau' in {0.3..0.5} holding
the sampled victim set fixed (an approximation, since changing tau in a deployed
tracker also changes which objects are tracked).

Run:  conda activate reclat && python scripts/stats_09_correlates_tau.py
Output: results/tables/stats09_correlates_tau/summary_<ts>.json
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from reclat.paths import table_path, timestamp  # noqa: E402

EXP = 'exp06_jdt3d_optimized_attack'
TW = table_path(EXP, 'victims', '20261120_124924', 'csv')     # two-wheeler run
ALL = table_path(EXP, 'victims', '20261126_000300', 'csv')    # car+pedestrian run
RANGE_BINS = [(0, 15), (15, 25), (25, 35), (35, 55)]


def load(path):
    R = list(csv.DictReader(open(path)))
    for r in R:
        r['conf'] = float(r['victim_clean_mean_score'])
        r['range'] = float(r['victim_range_m'])
        r['erased'] = int(r['best_frames_below_active']) > 0
        r['minscore'] = float(r['best_victim_min_score_after'])
    return R


def by_range(R):
    out = {}
    for lo, hi in RANGE_BINS:
        sub = [r for r in R if lo <= r['range'] < hi]
        if sub:
            out[f'{lo}-{hi}m'] = dict(
                n=len(sub),
                erased_rate=round(sum(r['erased'] for r in sub) / len(sub), 3),
                mean_conf=round(float(np.mean([r['conf'] for r in sub])), 3))
    return out


def main():
    tw, allc = load(TW), load(ALL)
    # correlation of clean confidence with range (lower confidence farther out)
    def corr(R):
        a = np.array([r['conf'] for r in R]); b = np.array([r['range'] for r in R])
        return round(float(np.corrcoef(a, b)[0, 1]), 3)

    # tau-sensitivity on two-wheelers: erasable if min score after < tau'
    taus = [0.30, 0.35, 0.40, 0.45, 0.50]
    tau_rate = {f'{t:.2f}': round(sum(r['minscore'] < t for r in tw) / len(tw), 3) for t in taus}

    summary = dict(
        timestamp=timestamp(),
        two_wheeler=dict(n=len(tw), conf_range_corr=corr(tw), erasure_by_range=by_range(tw)),
        car_pedestrian=dict(n=len(allc), conf_range_corr=corr(allc), erasure_by_range=by_range(allc)),
        tau_sensitivity_two_wheeler=dict(
            note='erasable if post-attack min score < tau; victim set held fixed at the sampled set',
            rate_by_tau=tau_rate),
    )
    stamp = summary['timestamp']
    json.dump(summary, open(table_path('stats09_correlates_tau', 'summary', stamp, 'json'), 'w'), indent=2)
    print(json.dumps(summary, indent=2))
    print(f"\n>> two-wheeler conf vs range corr = {summary['two_wheeler']['conf_range_corr']} "
          f"(negative = farther -> lower confidence -> more erasable)")
    print(f">> tau-sensitivity: {tau_rate}")
    print(f"wrote {table_path('stats09_correlates_tau', 'summary', stamp, 'json')}")


if __name__ == '__main__':
    main()
