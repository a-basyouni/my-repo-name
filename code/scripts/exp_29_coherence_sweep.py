"""Phase 2 (final): the coherence trade-off curve. Is there a sweet spot that is both undetectable
AND potent?

exp_28 gave two endpoints: original decoy (persistence inconsistency 0.31, erasure 67%) and fully
coherent decoy (0.00, 24%). A smart adaptive attacker would use PARTIAL coherence: reuse just enough
points to sit at the real-car inconsistency level (~0.087, invisible to a temporal detector) while
keeping enough fresh points for potency. This sweeps the coherence fraction c and measures both the
detector inconsistency and the erasure, to map the full trade-off curve.

Per sweep the decoy injects c*budget COHERENT points (stable template prefix, ego-compensated) plus
(1-c)*budget FRESH points (resampled by cast_box). c=0 -> original; c=1 -> fully coherent. If no c
achieves inconsistency <= 0.087 AND high erasure, temporal detection bounds the attacker (strong).
If a sweet spot exists, detection is evadable (we report that honestly). GPU.

Run: conda activate reclat && python scripts/exp_29_coherence_sweep.py \
        --version v1.0-trainval --dataroot ~/data/nuscenes_trainval
Output: results/tables/exp29_coherence_sweep/{cases,summary}_<ts>.{csv,json}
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
from exp_06_jdt3d_optimized_attack import ACTIVE, CAR, find  # noqa: E402
from reclat.data import SceneStream, assemble  # noqa: E402
from reclat.jdt3d import JDT3DTracker  # noqa: E402
from reclat.paths import table_path, timestamp  # noqa: E402
from reclat.raycast import SensorModel, cast_box, occlude, realistic_budget  # noqa: E402

EXP = 'exp29_coherence_sweep'
DET_CSV = ROOT / 'results/tables/exp06_jdt3d_optimized_attack/victims_20261120_124924.csv'
K, AFTER, RAMP, THRESH = 10, 6, 3, 0.3
C_LEVELS = [0.0, 0.25, 0.5, 0.75, 0.9, 1.0]
REAL_CAR = 0.087          # real persisting-car inconsistency (exp_27): the detection floor


def stable_rng(*parts):
    h = hashlib.sha256('|'.join(str(p) for p in parts).encode()).hexdigest()
    return np.random.default_rng(int(h[:16], 16))


def inject_partial(stream, clouds, template, center_a, yaw_a, anchor, attacked, c, seed):
    out, decoy = dict(clouds), {}
    budget = realistic_budget(float(np.hypot(center_a[0], center_a[1])))
    n_coh_full, n_fresh_full = int(budget * c), budget - int(budget * c)
    M = len(template)
    rng_f = stable_rng(seed)
    for idx, j in enumerate(attacked):
        T = stream.transform(anchor, j)
        ramp = min(1.0, (idx + 1) / RAMP)
        nc = min(int(n_coh_full * ramp), M)
        coh = template[:nc].copy()
        if nc:
            coh[:, :3] = (template[:nc, :3] @ T[:3, :3].T + T[:3, 3]).astype(np.float32)
        nf = int(n_fresh_full * ramp)
        sensor = SensorModel.from_sweep(clouds[j])
        if nf > 0:
            cj = (T[:3, :3] @ center_a + T[:3, 3]).astype(np.float32)
            dyaw = np.arctan2(T[1, 0], T[0, 0])
            fresh = cast_box(sensor, cj, CAR, yaw_a + dyaw, max_points=nf, rng=rng_f)
        else:
            fresh = np.zeros((0, coh.shape[1] if nc else 5), dtype=np.float32)
        dec = np.concatenate([coh, fresh]) if (nc or len(fresh)) else np.zeros((0, 5), np.float32)
        decoy[j] = dec
        if len(dec):
            out[j] = occlude(np.concatenate([clouds[j], dec]), dec, sensor.az_step)
    return out, decoy


def persistence_inc(stream, clouds, decoy, attacked):
    vals = []
    for idx, j in enumerate(attacked):
        if idx < RAMP or len(decoy.get(j, [])) == 0:
            continue
        prev_j = attacked[idx - 1]
        T = stream.transform(prev_j, j)
        prev_real = clouds[prev_j][:, :3] @ T[:3, :3].T + T[:3, 3]
        prev = prev_real
        if len(decoy.get(prev_j, [])):
            prev = np.concatenate([prev_real, decoy[prev_j][:, :3] @ T[:3, :3].T + T[:3, 3]])
        d, _ = cKDTree(prev).query(decoy[j][:, :3], k=1)
        vals.append(float(np.mean(d > THRESH)))
    return float(np.mean(vals)) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--version', default='v1.0-trainval')
    ap.add_argument('--dataroot', default='/home/abdallah/data/nuscenes_trainval')
    args = ap.parse_args()
    victims = [r for r in _csv.DictReader(open(DET_CSV)) if int(r['best_frames_below_active']) > 0]
    print(f'{len(victims)} victims x {len(C_LEVELS)} coherence levels', flush=True)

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
            template = cast_box(SensorModel.from_sweep(clouds[k0]), center, CAR, byaw, max_points=None,
                                rng=stable_rng('tmpl', scene, vid))

            row = dict(scene=scene, victim=vid, vclass=r['victim_class'])
            for c in C_LEVELS:
                atk, dec = inject_partial(stream, clouds, template, center, byaw, k0, attacked, c,
                                          seed=('f', scene, vid))
                trk.set_state(before[dirty[0]])
                for i in dirty:
                    step(atk, i, False)
                below = 0
                for i in follow:
                    o = step(clouds, i, True)
                    j = find(o, vbox[i], vlabel)
                    s = float(o.scores[j]) if j >= 0 else 0.0
                    below += int(s < ACTIVE <= vscore[i])
                row[f'c{c}_erased'] = int(below > 0)
                row[f'c{c}_persist'] = round(persistence_inc(stream, clouds, dec, attacked) or 0.0, 3)
            cases.append(row)
            print(f"  {scene} {r['victim_class']:10s} | "
                  + " ".join(f"c{c}:{row[f'c{c}_erased']}/{row[f'c{c}_persist']}" for c in C_LEVELS), flush=True)

    stamp = timestamp()
    n = len(cases)
    curve = {}
    for c in C_LEVELS:
        er = round(sum(x[f'c{c}_erased'] for x in cases) / n, 3) if n else None
        inc = round(float(np.mean([x[f'c{c}_persist'] for x in cases])), 3) if n else None
        undetectable = inc is not None and inc <= REAL_CAR
        curve[str(c)] = dict(erasure_rate=er, persistence_inconsistency=inc, undetectable=undetectable)
    # sweet spot = any level that is undetectable AND erases notably above the fully-coherent floor
    coh_floor = curve[str(1.0)]['erasure_rate'] or 0
    sweet = [c for c in C_LEVELS if curve[str(c)]['undetectable']
             and (curve[str(c)]['erasure_rate'] or 0) > coh_floor + 0.1]
    summary = dict(timestamp=stamp, n_victims=n, ramp_sweeps=RAMP, thresh_m=THRESH,
                   real_car_floor=REAL_CAR, coherence_levels=C_LEVELS, curve=curve,
                   sweet_spot_levels=sweet,
                   note='Trade-off curve: erasure vs detector inconsistency across coherence c. '
                        '"undetectable" = persistence inconsistency <= real-car floor 0.087. A sweet '
                        'spot (undetectable AND potent) would mean temporal detection is evadable; its '
                        'absence means detection bounds the attacker.')
    if cases:
        with open(table_path(EXP, 'cases', stamp, 'csv'), 'w', newline='') as f:
            w = _csv.DictWriter(f, fieldnames=list(cases[0])); w.writeheader(); w.writerows(cases)
    json.dump(summary, open(table_path(EXP, 'summary', stamp, 'json'), 'w'), indent=2)
    print(json.dumps(summary, indent=2))
    print(f"wrote {table_path(EXP, 'summary', stamp, 'json')}")


if __name__ == '__main__':
    main()
