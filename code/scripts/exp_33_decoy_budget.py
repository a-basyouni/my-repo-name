"""Phase-4 revision (Priority 4): is the coherent decoy's reduced potency a point/voxel-budget
effect rather than coherence alone?

The coherent decoy (exp_28/exp_29) reuses ONE world-fixed template across the attacked sweeps,
ego-compensated, while the original decoy resamples the box independently each sweep. Because JDT3D
voxelizes a 10-sweep accumulation, the resampled original fills many DISTINCT voxels (fresh points
each sweep), whereas the coherent decoy's repeated world points collapse to roughly one sweep's
worth of distinct voxels. A reviewer can fairly ask whether the coherent decoy simply delivers fewer
distinct returns to the voxelizer, so the drop in potency would be a changed effective budget, not
temporal coherence. We measure it: for each erased victim, for both decoys, the mean per-sweep
point count, the stacked point count over all attacked sweeps, and the number of UNIQUE occupied
voxels (at JDT3D's [0.075, 0.075, 0.2] voxel size) in the attack-key-frame accumulation.

GPU (clean pass to locate each victim box; decoy construction is CPU raycasting).

Run: conda activate reclat && python scripts/exp_33_decoy_budget.py \
        --version v1.0-trainval --dataroot ~/data/nuscenes_trainval
Output: results/tables/exp33_decoy_budget/{cases,summary}_<ts>.{csv,json}
"""
import argparse
import csv as _csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from exp_06_jdt3d_optimized_attack import CAR  # noqa: E402
from exp_28_coherent_decoy import (K, RAMP, build_template, inject_coherent,  # noqa: E402
                                   stable_rng)
from reclat.data import SceneStream, assemble  # noqa: E402
from reclat.jdt3d import JDT3DTracker  # noqa: E402
from reclat.paths import table_path, timestamp  # noqa: E402
from reclat.raycast import SensorModel, cast_box, realistic_budget  # noqa: E402

EXP = 'exp33_decoy_budget'
DET_CSV = ROOT / 'results/tables/exp06_jdt3d_optimized_attack/victims_20261120_124924.csv'  # full-150-val E1 pool
VOXEL = np.array([0.075, 0.075, 0.2], dtype=np.float64)


def unique_voxels(points_k0, pc_range):
    """Number of distinct occupied voxels among points (in the k0 ego frame)."""
    if len(points_k0) == 0:
        return 0
    lo = pc_range[:3].astype(np.float64)
    vox = np.floor((points_k0[:, :3].astype(np.float64) - lo) / VOXEL).astype(np.int64)
    return int(len({tuple(v) for v in vox}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--version', default='v1.0-trainval')
    ap.add_argument('--dataroot', default='/home/abdallah/data/nuscenes_trainval')
    args = ap.parse_args()
    victims = [r for r in _csv.DictReader(open(DET_CSV)) if int(r['best_frames_below_active']) > 0]
    print(f'{len(victims)} erased victims', flush=True)

    from nuscenes.nuscenes import NuScenes
    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    names = [s['name'] for s in nusc.scene]
    trk = JDT3DTracker()
    pc_range = trk.pc_range
    by_scene = {}
    for r in victims:
        by_scene.setdefault(r['scene'], []).append(r)

    cases = []
    for scene, vrows in by_scene.items():
        stream = SceneStream(nusc, names.index(scene))
        keys = [i for i, f in enumerate(stream.frames) if f.is_key_frame and i >= trk.n_sweeps]
        clouds = {j: stream.load(j) for j in range(len(stream))}
        trk.reset()
        clean = {}
        for i in keys:
            pts = assemble(stream, i, clouds, n_sweeps=trk.n_sweeps, pc_range=trk.pc_range)
            f = stream.frames[i]
            clean[i] = trk(pts, f.timestamp, f.lidar2global)

        for r in vrows:
            a = int(r['attack_key'])
            if a >= len(keys):
                continue
            k0 = keys[a]
            vid = r['victim']
            if vid not in clean[k0].ids:
                continue
            attacked = list(range(k0 - K, k0))
            vbox0 = clean[k0].boxes[clean[k0].ids.index(vid)]
            bd, ba = float(r['best_distance_m']), np.radians(float(r['best_angle_deg']))
            byaw = np.radians(float(r['best_yaw_deg']))
            center = (vbox0[:3] + np.array([bd * np.cos(ba), bd * np.sin(ba), 0.0])).astype(np.float32)
            budget = realistic_budget(float(np.hypot(center[0], center[1])))

            # original decoy: resample box independently each sweep (same path as exp_28)
            rng_o = stable_rng(1, scene, vid)
            orig_dec = {}
            for j in attacked:
                T = stream.transform(k0, j)
                cj = (T[:3, :3] @ center + T[:3, 3]).astype(np.float32)
                dyaw = np.arctan2(T[1, 0], T[0, 0])
                orig_dec[j] = cast_box(SensorModel.from_sweep(clouds[j]), cj, CAR, byaw + dyaw,
                                       max_points=budget, rng=rng_o)

            # coherent decoy: one world template projected + ramped each sweep (same path as exp_28)
            template = build_template(clouds, k0, center, byaw, seed=int(stable_rng(2, scene, vid).integers(2**31)))
            _, coh_dec = inject_coherent(stream, clouds, template, center, k0, attacked)

            def metrics(dec):
                per = [len(dec.get(j, [])) for j in attacked]
                # transform each attacked sweep's decoy points into the k0 ego frame and stack
                stack = []
                for j in attacked:
                    p = dec.get(j)
                    if p is None or len(p) == 0:
                        continue
                    T = stream.transform(j, k0)                 # sweep j -> k0 ego frame
                    stack.append(p[:, :3] @ T[:3, :3].T + T[:3, 3])
                allp = np.concatenate(stack) if stack else np.zeros((0, 3))
                return (round(float(np.mean(per)), 1), int(sum(per)), unique_voxels(allp, pc_range))

            o_per, o_stack, o_vox = metrics(orig_dec)
            c_per, c_stack, c_vox = metrics(coh_dec)
            cases.append(dict(
                scene=scene, victim=vid, vclass=r['victim_class'], budget=budget,
                orig_per_sweep=o_per, orig_stacked=o_stack, orig_unique_voxels=o_vox,
                coh_per_sweep=c_per, coh_stacked=c_stack, coh_unique_voxels=c_vox,
                voxel_ratio=round(c_vox / o_vox, 3) if o_vox else None))
            print(f"  {scene} {r['victim_class']:10s} | "
                  f"orig vox {o_vox} (stack {o_stack}) | coh vox {c_vox} (stack {c_stack}) | "
                  f"ratio {cases[-1]['voxel_ratio']}", flush=True)

    stamp = timestamp()
    n = len(cases)

    def agg(key):
        v = [c[key] for c in cases if c[key] is not None]
        return round(float(np.mean(v)), 2) if v else None
    summary = dict(
        timestamp=stamp, n_victims=n, voxel_size=VOXEL.tolist(),
        original=dict(per_sweep=agg('orig_per_sweep'), stacked=agg('orig_stacked'),
                      unique_voxels=agg('orig_unique_voxels')),
        coherent=dict(per_sweep=agg('coh_per_sweep'), stacked=agg('coh_stacked'),
                      unique_voxels=agg('coh_unique_voxels')),
        mean_voxel_ratio_coh_over_orig=agg('voxel_ratio'),
        note='Per-sweep points are comparable between decoys; the coherent decoy reuses world-fixed '
             'points, so after ego-compensation into the attack-key frame it occupies far fewer '
             'UNIQUE voxels than the resampled original. If coherent unique_voxels << original, the '
             'coherent decoy\'s reduced potency conflates temporal coherence with a smaller effective '
             'distinct-return budget delivered to the voxelizer.')
    if cases:
        with open(table_path(EXP, 'cases', stamp, 'csv'), 'w', newline='') as f:
            w = _csv.DictWriter(f, fieldnames=list(cases[0])); w.writeheader(); w.writerows(cases)
    json.dump(summary, open(table_path(EXP, 'summary', stamp, 'json'), 'w'), indent=2)
    print(json.dumps(summary, indent=2))
    print(f"wrote {table_path(EXP, 'summary', stamp, 'json')}")


if __name__ == '__main__':
    main()
