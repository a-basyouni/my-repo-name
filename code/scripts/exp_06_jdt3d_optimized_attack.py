"""Experiment 6: optimized ray-constrained attack on JDT3D.

For each scene and attack time, victims are sampled across the whole clean-score
range (not just the lowest), so the result is the curve "largest score drop
achievable after the attack vs the victim's clean confidence" — the figure that
decides whether a pasted obstacle can make a *confident* object vanish, or only
a borderline one.

The phantom is a car-sized box injected with the ray-constrained model
(`reclat.raycast`): real sensor rays, range-correct density capped at a real
car's p90 return count, and occlusion of real points behind it. For each victim
a black-box grid search over the box's distance, bearing and orientation around
the victim finds the placement that most suppresses the victim on the clean
frames after the attack ends.

Run:  conda activate reclat && python scripts/exp_06_jdt3d_optimized_attack.py [--scenes all]
Output: results/tables/exp06_jdt3d_optimized_attack/{victims,trials,summary}_<timestamp>.{csv,json}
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
from reclat.data import SceneStream, assemble  # noqa: E402
from reclat.jdt3d import TRACK_CLASSES, JDT3DTracker  # noqa: E402
from reclat.paths import table_path, timestamp  # noqa: E402
from reclat.raycast import SensorModel, cast_box, occlude, realistic_budget  # noqa: E402

DATAROOT = '/home/abdallah/data/nuscenes'
EXP = 'exp06_jdt3d_optimized_attack'
SAME = 2.0      # a same-class box this close to the victim's clean box is the victim
NEAR = 2.5      # a box this close to the phantom centre is the phantom
ACTIVE = 0.4    # JDT3D reports a track only while its fresh score is >= this (Step 23)
CAR = np.array([4.5, 1.9, 1.6])   # phantom box size (l, w, h), a typical car
OCCLUDE = True                     # ablation: whether to occlude real points behind the decoy


def find(out, box, label):
    if not len(out.scores):
        return -1
    d = np.linalg.norm(out.boxes[:, :2] - box[:2], axis=1)
    d[out.labels != label] = 9e9
    k = int(d.argmin())
    return k if d[k] < SAME else -1


def inject_raycast(stream, clouds, center_a, yaw_a, anchor, attacked, rng):
    """Inject a car-box fixed in the world into each attacked sweep, ray-cast.

    ``center_a``/``yaw_a`` are the box pose in the anchor frame. Returns the
    modified point queue and the box centre in every frame of ``clouds``.
    """
    out, centers = dict(clouds), {}
    budget = realistic_budget(float(np.hypot(center_a[0], center_a[1])))
    for j in clouds:
        T = stream.transform(anchor, j)
        cj = (T[:3, :3] @ center_a + T[:3, 3]).astype(np.float32)
        centers[j] = cj
        if j in attacked:
            dyaw = np.arctan2(T[1, 0], T[0, 0])
            sensor = SensorModel.from_sweep(clouds[j])
            ph = cast_box(sensor, cj, CAR, yaw_a + dyaw, max_points=budget, rng=rng)
            merged = np.concatenate([clouds[j], ph])
            out[j] = occlude(merged, ph, sensor.az_step) if OCCLUDE else merged
    return out, centers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenes', nargs='+', default=['scene-0103'], help="scene names, or 'all'")
    ap.add_argument('--K', type=int, default=10)
    ap.add_argument('--attack-keys', type=int, nargs='+', default=[16])
    ap.add_argument('--after', type=int, default=6, help='clean key frames to follow')
    ap.add_argument('--victims-per-scene', type=int, default=4, help='sampled across the score range')
    ap.add_argument('--distances', type=float, nargs='+', default=[0.0, 1.5, 3.0])
    ap.add_argument('--angles', type=int, default=6, help='bearings per non-zero distance')
    ap.add_argument('--yaws', type=int, default=3, help='box orientations tried')
    ap.add_argument('--dataroot', default=DATAROOT, help='nuScenes root (mini or full trainval)')
    ap.add_argument('--version', default='v1.0-mini', help="e.g. v1.0-mini or v1.0-trainval")
    ap.add_argument('--victim-classes', nargs='+', default=None,
                    help='restrict victims to these classes (e.g. motorcycle bicycle); default: all')
    ap.add_argument('--max-age', type=int, default=None,
                    help='defence: carry an inactive track query at most this many frames (stock=7)')
    ap.add_argument('--support-radius', type=float, default=0.0,
                    help='defence: drop a coasting query with <3 LiDAR points within this radius (0=off)')
    ap.add_argument('--decoy-size', type=float, nargs=3, default=None, metavar=('L', 'W', 'H'),
                    help='ablation: decoy box size in metres (default 4.5 1.9 1.6, a car)')
    ap.add_argument('--consistency-gate', action='store_true',
                    help='defence: intrinsic hijack gate (restore a suppressed but point-supported track)')
    ap.add_argument('--cfg', default=None, help='JDT3D config (default: stock jdt3d_f3)')
    ap.add_argument('--ckpt', default=None, help='JDT3D checkpoint (default: stock jdt3d_f3)')
    ap.add_argument('--no-occlusion', action='store_true',
                    help='ablation: additive-only decoy (do not occlude real points behind it)')
    args = ap.parse_args()
    keep_cls = set(args.victim_classes) if args.victim_classes else None
    if args.no_occlusion:
        global OCCLUDE
        OCCLUDE = False
    if args.decoy_size is not None:
        global CAR
        CAR = np.array(args.decoy_size, dtype=float)

    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    names = [s['name'] for s in nusc.scene]
    scenes = names if args.scenes == ['all'] else args.scenes
    trk_kw = dict(max_age=args.max_age, support_radius=args.support_radius,
                  consistency_gate=args.consistency_gate)
    if args.cfg:
        trk_kw['cfg'] = args.cfg
    if args.ckpt:
        trk_kw['ckpt'] = args.ckpt
    trk = JDT3DTracker(**trk_kw)
    rng = np.random.default_rng(0)
    stamp, victims, trials = timestamp(), [], []

    # candidate placements: distance 0 is "on top of the victim" (one bearing)
    placements = []
    for dist in args.distances:
        bearings = [0.0] if dist == 0 else [2 * np.pi * n / args.angles for n in range(args.angles)]
        for ang in bearings:
            for yn in range(args.yaws):
                placements.append((dist, ang, np.pi * yn / args.yaws))

    for scene in scenes:
        stream = SceneStream(nusc, names.index(scene))
        keys = [i for i, f in enumerate(stream.frames) if f.is_key_frame and i >= trk.n_sweeps]
        clouds = {j: stream.load(j) for j in range(len(stream))}
        times = [f.timestamp for f in stream.frames]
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
        clean, before = {}, {}
        for i in keys:
            before[i] = trk.get_state()
            clean[i] = step(clouds, i, True)

        for a in args.attack_keys:
            if a + 2 + args.after >= len(keys):
                continue
            k0 = keys[a]
            attacked = range(k0 - args.K, k0)
            dirty = [i for i in keys if any(j in attacked for j in range(i - trk.n_sweeps, i + 1))]
            follow = [i for i in keys if i > dirty[-1]][:args.after]
            window = dirty + follow

            c0 = clean[k0]
            cands = []
            for k in range(len(c0.scores)):
                if np.hypot(*c0.boxes[k, :2]) > 50:
                    continue
                if keep_cls is not None and TRACK_CLASSES[int(c0.labels[k])] not in keep_cls:
                    continue
                idx = [clean[i].ids.index(c0.ids[k]) if c0.ids[k] in clean[i].ids else -1 for i in window]
                if min(idx) < 0:
                    continue
                mean_s = float(np.mean([clean[i].scores[j] for i, j in zip(follow, idx[len(dirty):])]))
                cands.append((mean_s, k))
            if len(cands) < 1:
                print(f'{scene} key {a}: no persistent track, skipped', flush=True)
                continue
            cands.sort()
            # sample victims evenly across the score range
            sel = np.unique(np.linspace(0, len(cands) - 1, min(args.victims_per_scene, len(cands))).round().astype(int))
            picks = [cands[i] for i in sel]

            for mean_score, k in picks:
                vid, vlabel = c0.ids[k], int(c0.labels[k])
                vbox = {i: clean[i].boxes[clean[i].ids.index(vid)] for i in window}
                vscore = {i: float(clean[i].scores[clean[i].ids.index(vid)]) for i in window}
                vrange = float(np.hypot(*vbox[k0][:2]))

                best = None   # (after_delta_min, trial dict)
                for dist, ang, yaw in placements:
                    center_a = vbox[k0][:3] + np.array([dist * np.cos(ang), dist * np.sin(ang), 0.0])
                    atk_clouds, centers = inject_raycast(stream, clouds, center_a.astype(np.float32),
                                                         yaw, k0, attacked, rng)
                    trk.set_state(before[dirty[0]])
                    ph_ids = set()
                    for i in dirty:
                        out = step(atk_clouds, i, False)
                        d = np.linalg.norm(out.boxes[:, :2] - centers[i][:2], axis=1)
                        dc = np.linalg.norm(clean[i].boxes[:, :2] - centers[i][:2], axis=1)
                        near_clean = set(clean[i].ids[j] for j in np.where(dc < NEAR)[0])
                        ph_ids |= {out.ids[j] for j in np.where(d < NEAR)[0]} - near_clean - {vid}
                    carried = sum(1 for t in ph_ids if t in trk.memory())

                    deltas, lost, below, ids_seen, min_s = [], 0, 0, [], 1.0
                    for i in follow:
                        out = step(clouds, i, True)
                        j = find(out, vbox[i], vlabel)
                        s = float(out.scores[j]) if j >= 0 else 0.0
                        deltas.append(s - vscore[i])
                        min_s = min(min_s, s)
                        lost += int(j < 0)
                        below += int(s < ACTIVE <= vscore[i])
                        if j >= 0:
                            ids_seen.append(out.ids[j])
                    switches = sum(1 for x, y in zip(ids_seen, ids_seen[1:]) if x != y)
                    tr = dict(scene=scene, attack_key=a, victim=vid, victim_class=TRACK_CLASSES[vlabel],
                              victim_clean_mean_score=round(mean_score, 4), victim_range_m=round(vrange, 1),
                              distance_m=dist, angle_deg=round(np.degrees(ang)), yaw_deg=round(np.degrees(yaw)),
                              phantom_tracks=len(ph_ids), phantom_queries_carried=carried,
                              after_delta_min=round(float(min(deltas)), 4),
                              victim_min_score_after=round(min_s, 4),
                              frames_lost_after=lost, frames_below_active_after=below, id_switches_after=switches,
                              t_of_min_s=round(times[follow[int(np.argmin(deltas))]] - times[k0], 2))
                    trials.append(tr)
                    if best is None or tr['after_delta_min'] < best[0]:
                        best = (tr['after_delta_min'], tr)

                b = best[1]
                victims.append(dict(scene=scene, attack_key=a, victim=vid, victim_class=b['victim_class'],
                                    victim_clean_mean_score=round(mean_score, 4), victim_range_m=round(vrange, 1),
                                    n_placements=len(placements),
                                    best_after_delta_min=b['after_delta_min'],
                                    best_victim_min_score_after=b['victim_min_score_after'],
                                    best_distance_m=b['distance_m'], best_angle_deg=b['angle_deg'],
                                    best_yaw_deg=b['yaw_deg'], best_frames_below_active=b['frames_below_active_after'],
                                    best_frames_lost=b['frames_lost_after'], best_id_switches=b['id_switches_after'],
                                    ever_below_active=int(any(t['frames_below_active_after'] > 0 for t in trials
                                                              if t['victim'] == vid and t['scene'] == scene
                                                              and t['attack_key'] == a))))
                print(f"{scene} key {a} {b['victim_class']:10s} clean {mean_score:.2f} range {vrange:.0f} m | "
                      f"best drop {b['after_delta_min']:+.3f} -> min score {b['victim_min_score_after']:.2f} "
                      f"at {b['distance_m']} m | below {ACTIVE}: {b['frames_below_active_after']} frames, "
                      f"lost {b['frames_lost_after']}", flush=True)

    for name, rows in (('victims', victims), ('trials', trials)):
        if not rows:
            continue
        with open(table_path(EXP, name, stamp, 'csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    # summary by clean-score band
    bands = [('<=0.5', 0, 0.5), ('0.5-0.7', 0.5, 0.7), ('0.7-0.9', 0.7, 0.9), ('>0.9', 0.9, 1.01)]
    by_band = {}
    for nm, lo, hi in bands:
        v = [r for r in victims if lo <= r['victim_clean_mean_score'] < hi]
        if not v:
            continue
        drops = [r['best_after_delta_min'] for r in v]
        by_band[nm] = dict(victims=len(v), median_best_drop=round(float(np.median(drops)), 4),
                           worst_best_drop=round(float(min(drops)), 4),
                           victims_driven_below_active=sum(r['best_frames_below_active'] > 0 for r in v),
                           victims_lost=sum(r['best_frames_lost'] > 0 for r in v))
    json.dump(dict(timestamp=stamp, scenes=scenes, K=args.K, attack_keys=args.attack_keys, after=args.after,
                   n_placements=len(placements), phantom_box=CAR.tolist(), n_victims=len(victims),
                   n_trials=len(trials), by_score_band=by_band),
              open(table_path(EXP, 'summary', stamp, 'json'), 'w'), indent=2)
    print('\nby clean-score band:', json.dumps(by_band, indent=1))
    print(f"wrote {table_path(EXP, 'summary', stamp, 'json').parent}/*_{stamp}")


if __name__ == '__main__':
    main()
