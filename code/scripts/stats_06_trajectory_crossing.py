"""Trajectory-crossing / closest-approach check for the erased two-wheelers.

stats_05 showed none of the erased VRUs are in the ego's same-lane corridor. This
asks the sharper safety question: over an extended horizon, does the VRU actually
come close to the ego (a real near-miss), and does that closest approach fall
*during the perception blackout* (the erasure window) -- the genuinely dangerous
case, where the ego is near a road user it cannot see. GPU-free: nuScenes GT.

Per victim: min ego--VRU distance over ~8 s from the attack, when it occurs, and
the min distance restricted to the blackout frames.
  near_miss        : closest approach <= NEAR m
  critical_blackout: VRU within NEAR m of the ego during the erasure window

Run:  conda activate reclat && python scripts/stats_06_trajectory_crossing.py \
          --version v1.0-trainval --dataroot ~/data/nuscenes_trainval
Output: results/tables/stats06_trajectory_crossing/{cases,summary}_<ts>.{csv,json}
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

EXP = 'stats06_trajectory_crossing'
TWO = {'vehicle.motorcycle': 'motorcycle', 'vehicle.bicycle': 'bicycle'}
N_SWEEPS, ATTACK_KEY, AFTER = 10, 16, 6
HORIZON = 16        # key frames from k0 to follow (~8 s at 2 Hz)
NEAR = 10.0         # m: a VRU this close to the ego that perception loses is a near-miss


def rel(T_l2g, p_global):
    Ti = np.linalg.inv(T_l2g)
    p = Ti[:3, :3] @ np.asarray(p_global) + Ti[:3, 3]
    return p[:2], float(np.hypot(p[0], p[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--version', default='v1.0-trainval')
    ap.add_argument('--dataroot', default='/home/abdallah/data/nuscenes_trainval')
    ap.add_argument('--victims', default=str(ROOT / 'results/tables/exp06_jdt3d_optimized_attack'
                                             / 'victims_20261016_173651.csv'))
    args = ap.parse_args()
    erased = [r for r in csv.DictReader(open(args.victims)) if int(r['best_frames_below_active']) > 0]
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
        horizon = [i for i in keys if i >= k0][:HORIZON]
        times = [f.timestamp for f in stream.frames]

        def tw(i):
            sd = nusc.get('sample_data', stream.frames[i].token)
            samp = nusc.get('sample', sd['sample_token'])
            T = stream.frames[i].lidar2global
            d = {}
            for a in samp['anns']:
                ann = nusc.get('sample_annotation', a)
                if ann['category_name'] in TWO:
                    d[ann['instance_token']] = rel(T, ann['translation'])
            return d

        gt0 = tw(k0)
        for r in vics:
            vr = float(r['victim_range_m'])
            cand = sorted((abs(rng - vr), tok) for tok, (_, rng) in gt0.items())
            if not cand:
                out.append(dict(scene=scene, victim=r['victim'], victim_class=r['victim_class'], matched=0))
                continue
            tok = cand[0][1]
            nerase = int(r['best_frames_below_active'])
            blackout = set(follow[:nerase])
            traj = []   # (i, range, in_blackout)
            for i in horizon:
                t = tw(i)
                if tok in t:
                    traj.append((i, t[tok][1], i in blackout))
            if not traj:
                out.append(dict(scene=scene, victim=r['victim'], victim_class=r['victim_class'], matched=0))
                continue
            rngs = [x[1] for x in traj]
            imin = int(np.argmin(rngs))
            bo = [x[1] for x in traj if x[2]]
            min_bo = min(bo) if bo else None
            out.append(dict(
                scene=scene, victim=r['victim'], victim_class=r['victim_class'], matched=1,
                erased_frames=nerase, range0=round(rngs[0], 1),
                min_dist=round(min(rngs), 1), t_min_s=round(times[traj[imin][0]] - times[k0], 1),
                min_dist_in_blackout=round(min_bo, 1) if min_bo is not None else None,
                near_miss=int(min(rngs) <= NEAR),
                critical_blackout=int(min_bo is not None and min_bo <= NEAR)))

    m = [r for r in out if r.get('matched')]
    summ = dict(timestamp=stamp, n_erased=len(erased), n_matched=len(m), near_m=NEAR,
                near_miss=sum(r.get('near_miss', 0) for r in m),
                critical_blackout=sum(r.get('critical_blackout', 0) for r in m))
    with open(table_path(EXP, 'cases', stamp, 'csv'), 'w', newline='') as f:
        fn = sorted({k for r in out for k in r})
        w = csv.DictWriter(f, fieldnames=fn); w.writeheader(); w.writerows(out)
    json.dump(summ, open(table_path(EXP, 'summary', stamp, 'json'), 'w'), indent=2)
    print(json.dumps(summ, indent=2))
    for r in sorted(m, key=lambda z: z.get('min_dist', 1e9)):
        print(f"  {r['scene']} {r['victim_class']:10s} min_dist={r.get('min_dist')}m "
              f"@{r.get('t_min_s')}s  in_blackout={r.get('min_dist_in_blackout')}m  "
              f"near_miss={r.get('near_miss')} critical={r.get('critical_blackout')}")
    print(f"\nwrote {table_path(EXP, 'summary', stamp, 'json').parent}/*_{stamp}")


if __name__ == '__main__':
    main()
