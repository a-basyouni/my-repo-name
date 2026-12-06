"""Are the exp_06 decoys physically realizable by a real LiDAR spoofer?

For every victim in an exp_06 run (and the subset the attack actually made
vanish), this measures what the injected car-box decoy demands of a spoofer and
checks it against the published capability envelope of real laser spoofing:

  injection  : NDSS 2024 "new-gen" spoofer injects 6,500 points over an 83 deg
               horizontal range at 99% success (>7k in a stronger config);
               Cao CCS'19 ~60 pts, Sun USENIX'20 ~200 pts were the old ceiling.
  removal    : NDSS 2025 moving-vehicle spoofer removes >=96% of real points
               within a 20 deg horizontal x 16 deg vertical window, and injects
               >=1k points against a vehicle at 60 km/h with auto-aiming.

The decoy is the CAR box (4.5 x 1.9 x 1.6 m) placed at the victim's range. We
report, per decoy range: points it needs (reclat.realistic_budget, the p90
real-car count the attack caps injection at), its horizontal/vertical angular
width seen from the ego sensor, and whether that fits the inject envelope and
the tighter remove window. A decoy is "fully realizable" only if both pass,
since the attack both adds the decoy and occludes points behind it.

Run:  conda activate reclat && python scripts/stats_03_physical_realizability.py [--run TS]
Output: results/tables/stats03_physical_realizability/{by_victim,summary}_<ts>.{csv,json}
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from reclat.paths import latest_stamp, table_path, timestamp  # noqa: E402
from reclat.raycast import realistic_budget  # noqa: E402

EXP_IN = 'exp06_jdt3d_optimized_attack'
EXP = 'stats03_physical_realizability'
CAR = np.array([4.5, 1.9, 1.6])   # decoy box (l, w, h), same as exp_06

# Published spoofing capability envelope (see module docstring for citations).
INJECT_MAX_POINTS = 6500   # NDSS 2024, 99% success
INJECT_HFOV_DEG = 83.0     # NDSS 2024
REMOVE_HFOV_DEG = 20.0     # NDSS 2025 MVS
REMOVE_VFOV_DEG = 16.0     # NDSS 2025 MVS
PRIOR_MAX_POINTS = 200     # Sun USENIX'20, the old ceiling


def angular_width_deg(size_m, range_m):
    """Full angle a box of given footprint/height subtends at the sensor."""
    half = size_m / 2.0
    return float(np.degrees(2 * np.arctan(half / max(range_m, 1.0))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default=None)
    run = ap.parse_args().run or latest_stamp(EXP_IN, 'victims')
    rows = list(csv.DictReader(open(table_path(EXP_IN, 'victims', run, 'csv'))))

    footprint = float(np.hypot(CAR[0], CAR[1]))   # worst-case width (diagonal)
    out = []
    for r in rows:
        rng = float(r['victim_range_m'])
        pts = realistic_budget(rng)
        hdeg = angular_width_deg(footprint, rng)
        vdeg = angular_width_deg(CAR[2], rng)
        vanished = int(r['best_frames_below_active']) > 0
        feas_inject = pts <= INJECT_MAX_POINTS and hdeg <= INJECT_HFOV_DEG
        feas_remove = hdeg <= REMOVE_HFOV_DEG and vdeg <= REMOVE_VFOV_DEG
        out.append(dict(
            scene=r['scene'], victim=r['victim'], victim_class=r['victim_class'],
            clean_score=float(r['victim_clean_mean_score']), range_m=rng, vanished=int(vanished),
            decoy_points_needed=pts, h_angle_deg=round(hdeg, 1), v_angle_deg=round(vdeg, 1),
            within_inject_envelope=int(feas_inject), within_remove_window=int(feas_remove),
            fully_realizable=int(feas_inject and feas_remove),
            within_old_2019_envelope=int(pts <= PRIOR_MAX_POINTS and feas_inject),
        ))

    def frac(sub, key):
        return (sum(r[key] for r in sub), len(sub),
                round(100 * sum(r[key] for r in sub) / max(len(sub), 1), 1))

    van = [r for r in out if r['vanished']]
    summary = dict(
        run=run, n_victims=len(out), n_vanished=len(van), decoy_box=CAR.tolist(),
        envelope=dict(inject_max_points=INJECT_MAX_POINTS, inject_hfov_deg=INJECT_HFOV_DEG,
                      remove_hfov_deg=REMOVE_HFOV_DEG, remove_vfov_deg=REMOVE_VFOV_DEG,
                      prior_2019_2020_max_points=PRIOR_MAX_POINTS),
        decoy_points=dict(min=min(r['decoy_points_needed'] for r in out),
                          max=max(r['decoy_points_needed'] for r in out),
                          median=int(np.median([r['decoy_points_needed'] for r in out]))),
        all_victims=dict(within_inject_envelope=frac(out, 'within_inject_envelope'),
                         within_remove_window=frac(out, 'within_remove_window'),
                         fully_realizable=frac(out, 'fully_realizable'),
                         within_old_2019_envelope=frac(out, 'within_old_2019_envelope')),
        vanished_only=dict(within_inject_envelope=frac(van, 'within_inject_envelope'),
                           within_remove_window=frac(van, 'within_remove_window'),
                           fully_realizable=frac(van, 'fully_realizable'),
                           within_old_2019_envelope=frac(van, 'within_old_2019_envelope')),
    )

    stamp = timestamp()
    with open(table_path(EXP, 'by_victim', stamp, 'csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    json.dump(summary, open(table_path(EXP, 'summary', stamp, 'json'), 'w'), indent=2)
    print(json.dumps(summary, indent=2))
    print(f"\nwrote {table_path(EXP, 'summary', stamp, 'json').parent}/*_{stamp}")


if __name__ == '__main__':
    main()
