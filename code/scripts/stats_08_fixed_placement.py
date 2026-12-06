"""Fixed-placement (reduced-knowledge) attack rate, from the exp_06 trials.

Reviewers noted the headline rate uses a per-victim search over 39 placements (an
oracle over placements). This computes what a simpler attacker achieves: pick ONE
placement (distance, bearing, orientation) and apply it to every victim. No new
run -- the full-val two-wheeler trials already recorded every victim x every
placement, so the fixed-policy rate is a selection over that table.

Reports: the best single placement's erasure rate (best-on-average policy), its
rate by confidence band, a natural "1.5 m beside" policy, and the oracle
(best-per-victim) rate for comparison.

Run:  conda activate reclat && python scripts/stats_08_fixed_placement.py [--run TS]
Output: results/tables/stats08_fixed_placement/summary_<ts>.json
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

EXP = 'exp06_jdt3d_optimized_attack'
BANDS = [('<=0.5', 0.0, 0.5), ('0.5-0.7', 0.5, 0.7), ('0.7-0.9', 0.7, 0.9), ('>0.9', 0.9, 1.01)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='20261016_173651')
    run = ap.parse_args().run
    rows = list(csv.DictReader(open(table_path(EXP, 'trials', run, 'csv'))))

    # index: victim key -> {placement -> erased?}, plus victim confidence
    vconf, by_place = {}, defaultdict(dict)
    for r in rows:
        vk = (r['scene'], r['attack_key'], r['victim'])
        vconf[vk] = float(r['victim_clean_mean_score'])
        p = (float(r['distance_m']), int(r['angle_deg']), int(r['yaw_deg']))
        by_place[p][vk] = int(r['frames_below_active_after']) > 0
    victims = list(vconf)
    n = len(victims)

    def rate_for(p, sub=None):
        d = by_place[p]
        vs = sub if sub is not None else victims
        er = [vk for vk in vs if d.get(vk, False)]
        return len(er), len(vs)

    # best single placement (best-on-average over all victims)
    best = max(by_place, key=lambda p: rate_for(p)[0])
    be, _ = rate_for(best)

    # oracle: victim erased if ANY placement erases it
    oracle = sum(1 for vk in victims if any(by_place[p].get(vk, False) for p in by_place))

    # by-band rate for the best fixed placement
    band = {}
    for nm, lo, hi in BANDS:
        sub = [vk for vk in victims if lo <= vconf[vk] < hi]
        if sub:
            e, t = rate_for(best, sub)
            band[nm] = dict(erased=e, n=t, rate=round(e / t, 3))

    # a natural "1.5 m beside" policy: best among distance==1.5 placements
    beside = [p for p in by_place if p[0] == 1.5]
    best_beside = max(beside, key=lambda p: rate_for(p)[0])
    bbe, _ = rate_for(best_beside)

    summary = dict(
        run=run, n_victims=n,
        oracle_best_per_victim=dict(erased=oracle, rate=round(oracle / n, 3)),
        fixed_best_placement=dict(distance_m=best[0], angle_deg=best[1], yaw_deg=best[2],
                                  erased=be, rate=round(be / n, 3), by_band=band),
        fixed_beside_1p5m=dict(distance_m=best_beside[0], angle_deg=best_beside[1],
                               yaw_deg=best_beside[2], erased=bbe, rate=round(bbe / n, 3)),
        note='fixed = one placement for all victims (reduced-knowledge); oracle = best placement per victim')
    stamp = timestamp()
    json.dump(summary, open(table_path('stats08_fixed_placement', 'summary', stamp, 'json'), 'w'), indent=2)
    print(json.dumps(summary, indent=2))
    print(f"\n>> oracle {oracle}/{n} ({100*oracle/n:.0f}%) vs best fixed placement {be}/{n} "
          f"({100*be/n:.0f}%); 0.5-0.7 band under fixed: "
          f"{band.get('0.5-0.7', {}).get('rate')}")
    print(f"wrote {table_path('stats08_fixed_placement', 'summary', stamp, 'json')}")


if __name__ == '__main__':
    main()
