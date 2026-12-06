"""Bootstrap confidence intervals for the exp_06 vanish rates.

The headline "20/75 two-wheelers (27%) driven below the reporting threshold" is a
point estimate; a reviewer wants an interval. Victims within a scene share the
scene's geometry and traffic, so we resample at the *scene* level (cluster
bootstrap, as in Step 21): draw scenes with replacement, pool their victims, and
recompute the rate. Reported overall and per clean-confidence band, 95% CI.

Run:  conda activate reclat && python scripts/stats_04_vanish_rate_ci.py [--run TS] [--iters 10000]
Output: results/tables/stats04_vanish_rate_ci/summary_<ts>.json
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from reclat.paths import latest_stamp, table_path, timestamp  # noqa: E402

EXP_IN = 'exp06_jdt3d_optimized_attack'
EXP = 'stats04_vanish_rate_ci'
BANDS = [('<=0.5', 0.0, 0.5), ('0.5-0.7', 0.5, 0.7), ('0.7-0.9', 0.7, 0.9), ('>0.9', 0.9, 1.01)]


def ci(fracs):
    a = np.array(fracs)
    return dict(mean=round(float(a.mean()), 3),
                lo=round(float(np.percentile(a, 2.5)), 3),
                hi=round(float(np.percentile(a, 97.5)), 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default=None)
    ap.add_argument('--iters', type=int, default=10000)
    args = ap.parse_args()
    run = args.run or latest_stamp(EXP_IN, 'victims')
    rows = list(csv.DictReader(open(table_path(EXP_IN, 'victims', run, 'csv'))))

    # group victims by scene; each victim -> (clean_score, vanished)
    by_scene = defaultdict(list)
    for r in rows:
        by_scene[r['scene']].append((float(r['victim_clean_mean_score']),
                                     int(r['best_frames_below_active']) > 0))
    scenes = list(by_scene)
    rng = np.random.default_rng(0)

    def rate(victims, lo=0.0, hi=1.01):
        sub = [v for v in victims if lo <= v[0] < hi]
        if not sub:
            return None
        return sum(v[1] for v in sub) / len(sub)

    # point estimates
    allv = [v for s in scenes for v in by_scene[s]]
    point = dict(overall=round(rate(allv), 3))
    for nm, lo, hi in BANDS:
        rv = rate(allv, lo, hi)
        point[nm] = None if rv is None else round(rv, 3)

    # cluster bootstrap over scenes
    boot = defaultdict(list)
    n = len(scenes)
    for _ in range(args.iters):
        pick = rng.choice(n, n, replace=True)
        victims = [v for i in pick for v in by_scene[scenes[i]]]
        boot['overall'].append(rate(victims))
        for nm, lo, hi in BANDS:
            r = rate(victims, lo, hi)
            if r is not None:
                boot[nm].append(r)

    out = dict(run=run, iters=args.iters, n_scenes=n, n_victims=len(allv),
               point_estimate=point, ci_95={k: ci(v) for k, v in boot.items()})
    stamp = timestamp()
    json.dump(out, open(table_path(EXP, 'summary', stamp, 'json'), 'w'), indent=2)
    print(json.dumps(out, indent=2))
    print(f"\nwrote {table_path(EXP, 'summary', stamp, 'json')}")


if __name__ == '__main__':
    main()
