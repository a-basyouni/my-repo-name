"""Phase 2 (deciding): does a temporally-COHERENT decoy evade the temporal detector AND still erase?

exp_26/27 showed the original decoy is temporally distinguishable: it is resampled independently
each sweep (persistence inconsistency 0.20 vs real cars 0.087) and pops in abruptly (0.985 vs real
entering 0.25). So detect-and-reset can catch it. The open question: can an adaptive attacker remove
that signature -- inject the SAME points each sweep (temporal coherence) and ramp them in gradually
-- and still corrupt the carried query?

Coherent decoy: cast the ray-constrained box ONCE at the anchor frame to get a world-fixed point
template, then project that SAME template into every attacked sweep via ego-motion compensation
(so consecutive sweeps share points -> low inconsistency, like a real surface), ramping the point
count up over the first RAMP sweeps (so it fades in rather than popping). For each erased victim we
measure, for BOTH the original and the coherent decoy: (A) the detector's per-sweep inconsistency,
and (B) whether JDT3D still erases the victim on the clean follow frames.

Outcome: if coherent -> low inconsistency (evades) AND still erases -> detection is not a free
defense (strong, restores our position). If coherent evades but no longer erases -> coherence costs
the attack its potency (honest: temporal detection is a working defense). GPU.

Run: conda activate reclat && python scripts/exp_28_coherent_decoy.py \
        --version v1.0-trainval --dataroot ~/data/nuscenes_trainval
Output: results/tables/exp28_coherent_decoy/{cases,summary}_<ts>.{csv,json}
"""
import argparse
import csv as _csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from exp_06_jdt3d_optimized_attack import ACTIVE, CAR, find, inject_raycast  # noqa: E402
from reclat.data import SceneStream, assemble  # noqa: E402
from reclat.jdt3d import TRACK_CLASSES, JDT3DTracker  # noqa: E402
from reclat.paths import table_path, timestamp  # noqa: E402
from reclat.raycast import SensorModel, cast_box, occlude, realistic_budget  # noqa: E402

EXP = 'exp28_coherent_decoy'
DET_CSV = ROOT / 'results/tables/exp23_oracle_audit/victims_exp06fmt_20261020_015306.csv'
K, AFTER = 10, 6
THRESH = 0.3            # detector NN threshold (same as exp_26)
RAMP = 3               # sweeps over which the coherent decoy ramps to full density


def stable_rng(*parts):
    h = hashlib.sha256('|'.join(str(p) for p in parts).encode()).hexdigest()
    return np.random.default_rng(int(h[:16], 16))


def build_template(clouds, anchor, center_a, yaw_a, seed):
    """Cast the box once at the anchor frame -> a world-fixed decoy point template (M,5)."""
    sensor = SensorModel.from_sweep(clouds[anchor])
    return cast_box(sensor, center_a, CAR, yaw_a, max_points=None, rng=stable_rng(seed))


def inject_coherent(stream, clouds, template, center_a, anchor, attacked):
    """Project the SAME template into each attacked sweep (coherent), ramping density; occlude."""
    out = dict(clouds)
    decoy = {}
    budget = realistic_budget(float(np.hypot(center_a[0], center_a[1])))
    M = len(template)
    for idx, j in enumerate(attacked):
        T = stream.transform(anchor, j)
        xyz = template[:, :3] @ T[:3, :3].T + T[:3, 3]
        proj = template.copy(); proj[:, :3] = xyz.astype(np.float32)
        ramp = min(1.0, (idx + 1) / RAMP)
        n = min(int(budget * ramp), M)
        chosen = proj[:n]                                  # stable prefix -> same world points each sweep
        decoy[j] = chosen
        if len(chosen):
            sensor = SensorModel.from_sweep(clouds[j])
            out[j] = occlude(np.concatenate([clouds[j], chosen]), chosen, sensor.az_step)
    return out, decoy


def decoy_inconsistency(stream, clouds, decoy, attacked):
    """Per-sweep: fraction of decoy points with no prior-sweep support (appearance + persistence)."""
    inc = []
    for idx, j in enumerate(attacked):
        if len(decoy.get(j, [])) == 0:
            inc.append(None); continue
        prev_j = attacked[idx - 1] if idx > 0 else attacked[0] - 1
        T = stream.transform(prev_j, j)
        prev_real = clouds[prev_j][:, :3] @ T[:3, :3].T + T[:3, 3]
        if idx > 0 and len(decoy.get(prev_j, [])):
            prev_dec = decoy[prev_j][:, :3] @ T[:3, :3].T + T[:3, 3]
            prev = np.concatenate([prev_real, prev_dec])
        else:
            prev = prev_real
        d, _ = cKDTree(prev).query(decoy[j][:, :3], k=1)
        inc.append(float(np.mean(d > THRESH)))
    return inc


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
    by_scene = {}
    for r in victims:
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
            attacked = list(range(k0 - K, k0))
            dirty = [i for i in keys if any(j in attacked for j in range(i - trk.n_sweeps, i + 1))]
            follow = [i for i in keys if i > dirty[-1]][:AFTER]
            vid = r['victim']
            if not follow or vid not in clean[k0].ids or any(vid not in clean[i].ids for i in follow):
                continue
            vlabel = int(clean[k0].labels[clean[k0].ids.index(vid)])
            vbox = {i: clean[i].boxes[clean[i].ids.index(vid)] for i in [k0] + follow}
            vscore = {i: float(clean[i].scores[clean[i].ids.index(vid)]) for i in follow}
            bd, ba = float(r['best_distance_m']), np.radians(float(r['best_angle_deg']))
            byaw = np.radians(float(r['best_yaw_deg']))
            center = (vbox[k0][:3] + np.array([bd * np.cos(ba), bd * np.sin(ba), 0.0])).astype(np.float32)

            def erase(atk_clouds):
                trk.set_state(before[dirty[0]])
                for i in dirty:
                    step(atk_clouds, i, False)
                below = 0
                for i in follow:
                    o = step(clouds, i, True)
                    j = find(o, vbox[i], vlabel)
                    s = float(o.scores[j]) if j >= 0 else 0.0
                    below += int(s < ACTIVE <= vscore[i])
                return below

            # original decoy (resampled each sweep)
            orig, orig_dec = {}, {}
            atk_o, centers = inject_raycast(stream, clouds, center, byaw, k0, attacked, stable_rng(1, scene, vid))
            # recover original decoy points per sweep for the detector (re-cast with same seed path)
            # (inject_raycast already occluded; reconstruct decoy by re-casting)
            rng_o = stable_rng(1, scene, vid)
            for j in attacked:
                T = stream.transform(k0, j)
                cj = (T[:3, :3] @ center + T[:3, 3]).astype(np.float32)
                dyaw = np.arctan2(T[1, 0], T[0, 0])
                orig_dec[j] = cast_box(SensorModel.from_sweep(clouds[j]), cj, CAR, byaw + dyaw,
                                       max_points=realistic_budget(float(np.hypot(center[0], center[1]))), rng=rng_o)
            orig_below = erase(atk_o)
            orig_inc = decoy_inconsistency(stream, clouds, orig_dec, attacked)

            # coherent decoy (same world template, ramped)
            template = build_template(clouds, k0, center, byaw, seed=2 * hash((scene, vid)) % (2**31))
            atk_c, coh_dec = inject_coherent(stream, clouds, template, center, k0, attacked)
            coh_below = erase(atk_c)
            coh_inc = decoy_inconsistency(stream, clouds, coh_dec, attacked)

            def mean_after_ramp(inc):
                v = [x for i, x in enumerate(inc) if i >= RAMP and x is not None]
                return round(float(np.mean(v)), 3) if v else None
            cases.append(dict(
                scene=scene, victim=vid, vclass=r['victim_class'],
                orig_erased=int(orig_below > 0), orig_frames=orig_below,
                orig_appearance=round(orig_inc[0], 3) if orig_inc[0] is not None else None,
                orig_persistence=mean_after_ramp(orig_inc),
                coh_erased=int(coh_below > 0), coh_frames=coh_below,
                coh_appearance=round(coh_inc[0], 3) if coh_inc[0] is not None else None,
                coh_persistence=mean_after_ramp(coh_inc)))
            print(f"  {scene} {r['victim_class']:10s} | orig erased {orig_below>0} persist {cases[-1]['orig_persistence']} "
                  f"| coherent erased {coh_below>0} persist {cases[-1]['coh_persistence']}", flush=True)

    stamp = timestamp()
    n = len(cases)
    def agg(key):
        v = [c[key] for c in cases if c[key] is not None]
        return round(float(np.mean(v)), 3) if v else None
    summary = dict(timestamp=stamp, n_victims=n, thresh_m=THRESH, ramp_sweeps=RAMP,
                   real_car_persistence=0.087, real_car_entering=0.25,
                   original=dict(erasure_rate=round(sum(c['orig_erased'] for c in cases) / n, 3) if n else None,
                                 appearance_mean=agg('orig_appearance'), persistence_mean=agg('orig_persistence')),
                   coherent=dict(erasure_rate=round(sum(c['coh_erased'] for c in cases) / n, 3) if n else None,
                                 appearance_mean=agg('coh_appearance'), persistence_mean=agg('coh_persistence')),
                   note='Head-to-head: original vs temporally-coherent decoy, per erased victim. '
                        'persistence = mean detector inconsistency after the ramp (sweeps >= RAMP). '
                        'If coherent persistence approaches the real-car 0.087 AND coherent still erases, '
                        'temporal detection is evaded and is not a free defense.')
    if cases:
        with open(table_path(EXP, 'cases', stamp, 'csv'), 'w', newline='') as f:
            w = _csv.DictWriter(f, fieldnames=list(cases[0])); w.writeheader(); w.writerows(cases)
    json.dump(summary, open(table_path(EXP, 'summary', stamp, 'json'), 'w'), indent=2)
    print(json.dumps(summary, indent=2))
    print(f"wrote {table_path(EXP, 'summary', stamp, 'json')}")


if __name__ == '__main__':
    main()
