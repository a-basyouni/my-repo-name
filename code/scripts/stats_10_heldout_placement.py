"""Held-out fixed-placement attack rate (scene-disjoint).

The fixed-placement number in stats_08 selects the best placement on the same
victims it reports (in-sample). This selects the placement on development scenes
and evaluates it on disjoint held-out scenes, over many random scene splits, so
the reported rate is not chosen on the test set. No new run: all victim x
placement outcomes are in the exp_06 trials table.

Run:  conda activate reclat && python scripts/stats_10_heldout_placement.py
Output: results/tables/stats10_heldout_placement/summary_<ts>.json
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from reclat.paths import table_path, timestamp  # noqa: E402

EXP = 'exp06_jdt3d_optimized_attack'
RUN = '20261120_124924'
N_SPLITS = 200


def main():
    rows = list(csv.DictReader(open(table_path(EXP, 'trials', RUN, 'csv'))))
    # victim -> scene; (victim, placement) -> erased
    vscene, by_place = {}, defaultdict(dict)
    for r in rows:
        vk = (r['scene'], r['attack_key'], r['victim'])
        vscene[vk] = r['scene']
        p = (float(r['distance_m']), int(r['angle_deg']), int(r['yaw_deg']))
        by_place[p][vk] = int(r['frames_below_active_after']) > 0
    victims = list(vscene)
    scenes = sorted(set(vscene.values()))
    placements = list(by_place)
    rng = np.random.default_rng(0)

    def rate(p, vs):
        return sum(by_place[p].get(vk, False) for vk in vs) / max(len(vs), 1)

    held = []
    chosen = defaultdict(int)
    for _ in range(N_SPLITS):
        perm = rng.permutation(scenes)
        dev = set(perm[:len(scenes) // 2]); test = set(perm[len(scenes) // 2:])
        dev_v = [vk for vk in victims if vscene[vk] in dev]
        test_v = [vk for vk in victims if vscene[vk] in test]
        if not dev_v or not test_v:
            continue
        best = max(placements, key=lambda p: rate(p, dev_v))     # select on dev
        chosen[best] += 1
        held.append(rate(best, test_v))                          # evaluate on held-out
    held = np.array(held)
    top = sorted(chosen.items(), key=lambda kv: -kv[1])[:3]

    summary = dict(
        timestamp=timestamp(), n_victims=len(victims), n_scenes=len(scenes), n_splits=len(held),
        heldout_rate_mean=round(float(held.mean()), 3),
        heldout_rate_ci=[round(float(np.percentile(held, 2.5)), 3),
                         round(float(np.percentile(held, 97.5)), 3)],
        in_sample_best_fixed=0.16, oracle_best_per_victim=0.27,
        most_selected_placements=[dict(distance_m=p[0], angle_deg=p[1], yaw_deg=p[2], chosen=c)
                                  for p, c in top],
        note='scene-disjoint: placement selected on dev scenes, rate measured on held-out scenes, '
             'over random 50/50 scene splits')
    stamp = summary['timestamp']
    json.dump(summary, open(table_path('stats10_heldout_placement', 'summary', stamp, 'json'), 'w'), indent=2)
    print(json.dumps(summary, indent=2))
    print(f"\n>> held-out fixed-placement rate: {100*held.mean():.0f}% "
          f"[{100*np.percentile(held,2.5):.0f}, {100*np.percentile(held,97.5):.0f}] "
          f"(in-sample best 16%, oracle 27%)")
    print(f"wrote {table_path('stats10_heldout_placement', 'summary', stamp, 'json')}")


if __name__ == '__main__':
    main()
