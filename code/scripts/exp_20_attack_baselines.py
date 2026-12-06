"""Attack-baseline suite on JDT3D (controlled comparison for Related Work).

Reviewers asked whether the persistent clean-follow residual is specific to our
ray-constrained decoy or appears under simpler disturbances. We replay four
perturbations on the same 75 two-wheeler victims (exp_06 run 20261016_173651), at
each victim's recorded best placement, under identical clean-follow measurement:

  none       no attack (sanity: erasure must be 0)
  removal    remove the victim's own returns for K sweeps, then stop (Cao'23-style
             disappearance; no decoy) -- does brief removal alone leave a residual?
  injection  inject the decoy, do NOT occlude behind it (injection-only)
  full       inject the decoy and occlude behind it (our complete decoy)

If removal recovers quickly while the full decoy persists, the residual is a
property of the carried-query hijack (a phantom the tracker keeps re-scoring onto
the victim), not of mere disappearance. GPU. Reuses exp_06 primitives.

Run:  conda activate reclat && python scripts/exp_20_attack_baselines.py \
          --version v1.0-trainval --dataroot ~/data/nuscenes_trainval
Output: results/tables/exp20_attack_baselines/{cases,summary}_<ts>.{csv,json}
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
from exp_06_jdt3d_optimized_attack import ACTIVE, CAR, find  # noqa: E402
from reclat.data import SceneStream, assemble  # noqa: E402
from reclat.jdt3d import JDT3DTracker  # noqa: E402
from reclat.paths import table_path, timestamp  # noqa: E402
from reclat.raycast import SensorModel, cast_box, occlude, realistic_budget  # noqa: E402

EXP = 'exp20_attack_baselines'
EXP6, RUN = 'exp06_jdt3d_optimized_attack', '20261126_000300'  # full-150-val E1 pool (83 victims)
K, AFTER = 10, 6
MODES = ['none', 'removal', 'injection', 'full']
REMOVE_R = 1.2            # m: radius around the victim centre whose returns removal drops


def perturb(stream, clouds, mode, decoy_a, yaw_a, vcenter_a, anchor, attacked, rng):
    """Return a modified point queue for the given attack mode.

    ``decoy_a`` is the decoy pose (beside the victim), ``vcenter_a`` the victim
    centre, both in the anchor frame. ``full``/``injection`` inject the decoy
    (with/without occlusion); ``removal`` drops the victim's own returns.
    """
    if mode == 'none':
        return dict(clouds)
    out = dict(clouds)
    budget = realistic_budget(float(np.hypot(decoy_a[0], decoy_a[1])))
    for j in clouds:
        if j not in attacked:
            continue
        T = stream.transform(anchor, j)
        if mode == 'removal':
            vc = (T[:3, :3] @ vcenter_a + T[:3, 3])[:2]
            d = np.hypot(clouds[j][:, 0] - vc[0], clouds[j][:, 1] - vc[1])
            out[j] = clouds[j][d > REMOVE_R]
        else:
            cj = (T[:3, :3] @ decoy_a + T[:3, 3]).astype(np.float32)
            dyaw = np.arctan2(T[1, 0], T[0, 0])
            sensor = SensorModel.from_sweep(clouds[j])
            ph = cast_box(sensor, cj, CAR, yaw_a + dyaw, max_points=budget, rng=rng)
            merged = np.concatenate([clouds[j], ph])
            out[j] = occlude(merged, ph, sensor.az_step) if mode == 'full' else merged
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--version', default='v1.0-trainval')
    ap.add_argument('--dataroot', default='/home/abdallah/data/nuscenes_trainval')
    args = ap.parse_args()
    rows = list(_csv.DictReader(open(table_path(EXP6, 'victims', RUN, 'csv'))))
    print(f'{len(rows)} victims x {len(MODES)} modes', flush=True)

    from nuscenes.nuscenes import NuScenes
    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    names = [s['name'] for s in nusc.scene]
    trk = JDT3DTracker()

    by_scene = {}
    for r in rows:
        by_scene.setdefault(r['scene'], []).append(r)

    cases = []
    for scene, vrows in by_scene.items():
        stream = SceneStream(nusc, names.index(scene))
        keys = [i for i, f in enumerate(stream.frames) if f.is_key_frame and i >= trk.n_sweeps]
        clouds = {j: stream.load(j) for j in range(len(stream))}
        cache = {}

        def step(cl, i, clean_input):
            if clean_input:
                if i not in cache:
                    cache[i] = assemble(stream, i, clouds, n_sweeps=trk.n_sweeps, pc_range=trk.pc_range)
                pts = cache[i]
            else:
                pts = assemble(stream, i, cl, n_sweeps=trk.n_sweeps, pc_range=trk.pc_range)
            f = stream.frames[i]
            return trk(pts, f.timestamp, f.lidar2global)

        trk.reset()
        before, clean = {}, {}
        for i in keys:
            before[i] = trk.get_state()
            clean[i] = step(clouds, i, True)

        for r in vrows:
            a = int(r['attack_key'])
            if a >= len(keys):
                continue
            k0 = keys[a]
            attacked = range(k0 - K, k0)
            dirty = [i for i in keys if any(j in attacked for j in range(i - trk.n_sweeps, i + 1))]
            follow = [i for i in keys if i > dirty[-1]][:AFTER]
            vid = r['victim']
            if not follow or vid not in clean[k0].ids or any(vid not in clean[i].ids for i in follow):
                continue
            vlabel = int(clean[k0].labels[clean[k0].ids.index(vid)])
            vbox = {i: clean[i].boxes[clean[i].ids.index(vid)] for i in [k0] + follow}
            vscore = {i: float(clean[i].scores[clean[i].ids.index(vid)]) for i in follow}
            vcenter = vbox[k0][:3].astype(np.float32)
            best_d = float(r['best_distance_m']); best_ang = np.radians(float(r['best_angle_deg']))
            yaw = np.radians(float(r['best_yaw_deg']))
            decoy = (vbox[k0][:3] + np.array([best_d * np.cos(best_ang),
                                              best_d * np.sin(best_ang), 0.0])).astype(np.float32)
            seed = abs(hash((scene, vid))) % (2 ** 32)

            row = dict(scene=scene, victim=vid, vclass=r['victim_class'],
                       clean_score=round(float(r['victim_clean_mean_score']), 3))
            for mode in MODES:
                rng = np.random.default_rng(seed)
                cl = perturb(stream, clouds, mode, decoy, yaw, vcenter, k0, attacked, rng)
                trk.set_state(before[dirty[0]])
                for i in dirty:
                    step(cl, i, False)
                below = 0
                for i in follow:
                    out = step(clouds, i, True)
                    j = find(out, vbox[i], vlabel)
                    s = float(out.scores[j]) if j >= 0 else 0.0
                    below += int(s < ACTIVE <= vscore[i])
                row[f'{mode}_erased'] = int(below > 0)
                row[f'{mode}_frames'] = below
            cases.append(row)
            print(f"  {scene} {r['victim_class']:10s} "
                  + " ".join(f"{m}:{row[f'{m}_erased']}" for m in MODES), flush=True)

    stamp = timestamp()
    n = len(cases)
    summary = dict(timestamp=stamp, source_run=RUN, n_victims=n, modes=MODES, remove_radius_m=REMOVE_R,
                   erasure_rate={m: round(sum(c[f'{m}_erased'] for c in cases) / n, 3) for m in MODES} if n else {},
                   mean_frames={m: round(float(np.mean([c[f'{m}_frames'] for c in cases])), 2) for m in MODES} if n else {},
                   note='Clean-follow erasure by perturbation mode on identical victims/placements. '
                        '"removal" drops the victim returns (no decoy); "injection"/"full" inject the '
                        'decoy without/with occlusion. A residual under full/injection but not removal '
                        'shows the persistence is the carried-query hijack, not mere disappearance.')
    if cases:
        with open(table_path(EXP, 'cases', stamp, 'csv'), 'w', newline='') as f:
            w = _csv.DictWriter(f, fieldnames=list(cases[0])); w.writeheader(); w.writerows(cases)
    json.dump(summary, open(table_path(EXP, 'summary', stamp, 'json'), 'w'), indent=2)
    print(json.dumps(summary, indent=2))
    print(f"wrote {table_path(EXP, 'summary', stamp, 'json').parent}/*_{stamp}")


if __name__ == '__main__':
    main()
