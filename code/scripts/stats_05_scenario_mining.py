"""Scenario mining for the closed-loop safety experiment (Option A).

For each two-wheeler the attack erased (exp_06 full-val run), reconstruct the
victim's trajectory relative to the ego over the erasure window from nuScenes
ground truth, and decide whether it is a collision-relevant, in-path case --
i.e. whether a planner would actually have needed to react to the road user it
can no longer see. GPU-free: nuScenes GT + geometry only.

in-path          : forward (x>0), within a lane-width corridor (|y|<=2.5 m),
                   and within braking range (<=40 m) at the attack moment.
closing          : the ego--VRU range decreases across the window.
collision_relevant: in-path and closing.

Run:  conda activate reclat && python scripts/stats_05_scenario_mining.py \
          --version v1.0-trainval --dataroot ~/data/nuscenes_trainval
Output: results/tables/stats05_scenario_mining/{cases,summary}_<ts>.{csv,json}
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from nuscenes.nuscenes import NuScenes

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from reclat.data import SceneStream  # noqa: E402
from reclat.paths import table_path, timestamp  # noqa: E402

EXP = 'stats05_scenario_mining'
TWO = {'vehicle.motorcycle': 'motorcycle', 'vehicle.bicycle': 'bicycle'}
N_SWEEPS = 10       # JDT3DTracker.n_sweeps, to replicate exp_06's dirty/follow split
ATTACK_KEY = 16
AFTER = 6
Y_CORR = 2.5        # lateral corridor half-width (m): ~half a lane + margin
R_BRAKE = 40.0      # range within which the object is braking-relevant (m)


def to_lidar(T_l2g, p_global):
    Ti = np.linalg.inv(T_l2g)
    return Ti[:3, :3] @ np.asarray(p_global) + Ti[:3, 3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--version', default='v1.0-trainval')
    ap.add_argument('--dataroot', default='/home/abdallah/data/nuscenes_trainval')
    ap.add_argument('--victims', default=str(ROOT / 'results/tables/exp06_jdt3d_optimized_attack'
                                             / 'victims_20261016_173651.csv'))
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.victims)))
    erased = [r for r in rows if int(r['best_frames_below_active']) > 0]
    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    names = [s['name'] for s in nusc.scene]
    stamp, out = timestamp(), []

    by_scene = {}
    for r in erased:
        by_scene.setdefault(r['scene'], []).append(r)

    for scene, vics in by_scene.items():
        stream = SceneStream(nusc, names.index(scene))
        keys = [i for i, f in enumerate(stream.frames) if f.is_key_frame and i >= N_SWEEPS]
        if ATTACK_KEY + 2 + AFTER >= len(keys):
            continue
        k0 = keys[ATTACK_KEY]
        attacked = range(k0 - N_SWEEPS, k0)
        dirty = [i for i in keys if any(j in attacked for j in range(i - N_SWEEPS, i + 1))]
        follow = [i for i in keys if i > dirty[-1]][:AFTER]
        window = [k0] + follow

        def two_wheelers(i):
            """GT two-wheelers at key frame i -> {instance_token: (xy_lidar, range)}."""
            sd = nusc.get('sample_data', stream.frames[i].token)
            samp = nusc.get('sample', sd['sample_token'])
            T = stream.frames[i].lidar2global
            d = {}
            for ann_tok in samp['anns']:
                ann = nusc.get('sample_annotation', ann_tok)
                if ann['category_name'] not in TWO:
                    continue
                p = to_lidar(T, ann['translation'])
                d[ann['instance_token']] = (p[:2], float(np.hypot(p[0], p[1])), ann['category_name'])
            return d

        gt_k0 = two_wheelers(k0)
        for r in vics:
            vr = float(r['victim_range_m'])
            # match the erased victim to the GT two-wheeler nearest its recorded range
            cand = [(abs(rng - vr), tok, xy, rng, cat) for tok, (xy, rng, cat) in gt_k0.items()]
            if not cand:
                out.append(dict(scene=scene, victim=r['victim'], victim_class=r['victim_class'],
                                matched=0, note='no GT two-wheeler at k0'))
                continue
            cand.sort()
            _, tok, xy0, rng0, cat = cand[0]
            # trajectory of that instance across the window
            traj = []
            for i in window:
                tw = two_wheelers(i)
                if tok in tw:
                    traj.append((i, tw[tok][0], tw[tok][1]))
            xs = [p[0] for _, p, _ in traj]
            ys = [p[1] for _, p, _ in traj]
            rngs = [rng for _, _, rng in traj]
            in_path = bool(xy0[0] > 0 and abs(xy0[1]) <= Y_CORR and rng0 <= R_BRAKE)
            closing = bool(len(rngs) >= 2 and rngs[-1] < rngs[0] - 0.5)
            out.append(dict(
                scene=scene, victim=r['victim'], victim_class=r['victim_class'], matched=1,
                match_range_err=round(cand[0][0], 2), erased_frames=int(r['best_frames_below_active']),
                x0=round(float(xy0[0]), 1), y0=round(float(xy0[1]), 1), range0=round(rng0, 1),
                min_range=round(min(rngs), 1) if rngs else None,
                in_path=int(in_path), closing=int(closing),
                collision_relevant=int(in_path and closing)))

    matched = [r for r in out if r.get('matched')]
    summary = dict(
        timestamp=stamp, n_erased=len(erased), n_matched=len(matched),
        in_path=sum(r.get('in_path', 0) for r in matched),
        closing=sum(r.get('closing', 0) for r in matched),
        collision_relevant=sum(r.get('collision_relevant', 0) for r in matched),
        in_path_frac=round(sum(r.get('in_path', 0) for r in matched) / max(len(matched), 1), 2),
        collision_relevant_frac=round(sum(r.get('collision_relevant', 0) for r in matched) / max(len(matched), 1), 2))

    with open(table_path(EXP, 'cases', stamp, 'csv'), 'w', newline='') as f:
        fn = sorted({k for r in out for k in r})
        w = csv.DictWriter(f, fieldnames=fn)
        w.writeheader(); w.writerows(out)
    json.dump(summary, open(table_path(EXP, 'summary', stamp, 'json'), 'w'), indent=2)
    print(json.dumps(summary, indent=2))
    for r in matched:
        print(f"  {r['scene']} {r['victim_class']:10s} x={r.get('x0')} y={r.get('y0')} "
              f"rng={r.get('range0')} erased={r.get('erased_frames')} "
              f"in_path={r.get('in_path')} closing={r.get('closing')}")
    print(f"\nwrote {table_path(EXP, 'summary', stamp, 'json').parent}/*_{stamp}")


if __name__ == '__main__':
    main()
