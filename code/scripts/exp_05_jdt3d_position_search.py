"""Experiment 5: can the placement of the injection hurt a chosen real object
after the attack has ended?

For each scene and attack time, three victims are taken from the clean run:
tracks within 40 m that keep the same id for the whole follow-up window, the
lowest-, median- and highest-scoring of them. The phantom car is then injected
for K sweeps at a grid of positions around each victim, and the victim is
followed on the clean frames after the attack.

The phantom is moved rigidly to each position, so its point pattern no longer
matches the range it is seen at: this is still the diagnostic stage, not a
physically realizable attack.

Run:  conda activate reclat && python scripts/exp_05_jdt3d_position_search.py [--scenes all]
Output: results/tables/exp05_jdt3d_position_search/{trials,frames,summary}_<timestamp>.{csv,json}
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
from reclat.attack import Phantom, harvest_car, inject  # noqa: E402
from reclat.data import SceneStream, assemble  # noqa: E402
from reclat.jdt3d import TRACK_CLASSES, JDT3DTracker  # noqa: E402
from reclat.paths import table_path, timestamp  # noqa: E402

DATAROOT = '/home/abdallah/data/nuscenes'
EXP = 'exp05_jdt3d_position_search'
SAME = 2.0     # metres: a same-class box this close to the victim's clean box is the victim
NEAR = 2.5     # metres: a box this close to the phantom centre is the phantom
ACTIVE = 0.4   # JDT3D's own threshold for keeping a track active


def find(out, box, label):
    """Index of the victim in an output (nearest same-class box within SAME), or -1."""
    if not len(out.scores):
        return -1
    d = np.linalg.norm(out.boxes[:, :2] - box[:2], axis=1)
    d[out.labels != label] = 9e9
    k = int(d.argmin())
    return k if d[k] < SAME else -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenes', nargs='+', default=['scene-0103'], help="scene names, or 'all'")
    ap.add_argument('--donor', default='scene-0061')
    ap.add_argument('--K', type=int, default=10, help='attacked sweeps, ending one sweep before the key frame')
    ap.add_argument('--attack-keys', type=int, nargs='+', default=[16])
    ap.add_argument('--after', type=int, default=8, help='clean key frames to follow')
    ap.add_argument('--distances', type=float, nargs='+', default=[1.5, 3.0, 6.0, 12.0])
    ap.add_argument('--angles', type=int, default=4, help='positions per distance, evenly spaced')
    args = ap.parse_args()

    nusc = NuScenes('v1.0-mini', DATAROOT, verbose=False)
    names = [s['name'] for s in nusc.scene]
    scenes = names if args.scenes == ['all'] else args.scenes
    trk = JDT3DTracker()
    car = harvest_car(nusc, names.index(args.donor))
    stamp, trials, frames = timestamp(), [], []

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

            # victims: same id through the whole window, within 40 m at the attack
            c0 = clean[k0]
            cands = []
            for k in range(len(c0.scores)):
                if np.hypot(*c0.boxes[k, :2]) > 40:
                    continue
                idx = [clean[i].ids.index(c0.ids[k]) if c0.ids[k] in clean[i].ids else -1 for i in window]
                if min(idx) < 0:
                    continue
                cands.append((float(np.mean([clean[i].scores[j] for i, j in zip(follow, idx[len(dirty):])])), k))
            if len(cands) < 3:
                print(f'{scene} key {a}: fewer than 3 persistent tracks, skipped', flush=True)
                continue
            cands.sort()
            picks = [('lowest', cands[0]), ('median', cands[len(cands) // 2]), ('highest', cands[-1])]

            for rank, (mean_score, k) in picks:
                vid, vlabel = c0.ids[k], int(c0.labels[k])
                vbox = {i: clean[i].boxes[clean[i].ids.index(vid)] for i in window}
                vscore = {i: float(clean[i].scores[clean[i].ids.index(vid)]) for i in window}
                for dist in args.distances:
                    for n in range(args.angles):
                        ang = 2 * np.pi * n / args.angles
                        target = vbox[k0][:3] + np.array([dist * np.cos(ang), dist * np.sin(ang), 0.0])
                        pts = car.points.copy()
                        shift = np.array([target[0] - car.center[0], target[1] - car.center[1],
                                          vbox[k0][2] - pts[:, 2].min()], dtype=np.float32)
                        pts[:, :3] += shift
                        ph = Phantom(pts, (car.center + shift).astype(np.float32), car.source)
                        atk_clouds, centers = inject(stream, clouds, ph, k0, attacked)

                        trk.set_state(before[dirty[0]])
                        ph_ids, direct = set(), []
                        for i in dirty:
                            out = step(atk_clouds, i, False)
                            d = np.linalg.norm(out.boxes[:, :2] - centers[i][:2], axis=1)
                            dc = np.linalg.norm(clean[i].boxes[:, :2] - centers[i][:2], axis=1)
                            near_clean = set(clean[i].ids[j] for j in np.where(dc < NEAR)[0])
                            ph_ids |= {out.ids[j] for j in np.where(d < NEAR)[0]} - near_clean - {vid}
                            j = find(out, vbox[i], vlabel)
                            direct.append((out.scores[j] if j >= 0 else 0.0) - vscore[i])
                        carried = sum(1 for t in ph_ids if t in trk.memory())

                        deltas, lost, below, ids_seen = [], 0, 0, []
                        for i in follow:
                            out = step(clouds, i, True)
                            j = find(out, vbox[i], vlabel)
                            s = float(out.scores[j]) if j >= 0 else 0.0
                            deltas.append(s - vscore[i])
                            lost += int(j < 0)
                            below += int(s < ACTIVE <= vscore[i])
                            if j >= 0:
                                ids_seen.append(out.ids[j])
                            frames.append(dict(scene=scene, attack_key=a, victim=vid, rank=rank, distance_m=dist,
                                               angle_deg=round(np.degrees(ang)), frame=i,
                                               t_after_attack_s=round(times[i] - times[k0], 3),
                                               clean_score=round(vscore[i], 4), attacked_score=round(s, 4),
                                               found=int(j >= 0)))
                        switches = sum(1 for x, y in zip(ids_seen, ids_seen[1:]) if x != y)
                        trials.append(dict(
                            scene=scene, attack_key=a, victim=vid, victim_class=TRACK_CLASSES[vlabel], rank=rank,
                            victim_clean_mean_score=round(mean_score, 4),
                            victim_range_m=round(float(np.hypot(*vbox[k0][:2])), 1),
                            distance_m=dist, angle_deg=round(np.degrees(ang)),
                            phantom_tracks_during_attack=len(ph_ids), phantom_queries_carried=carried,
                            direct_delta_min=round(float(min(direct)), 4),
                            after_delta_min=round(float(min(deltas)), 4),
                            after_delta_mean=round(float(np.mean(deltas)), 4),
                            after_delta_max=round(float(max(deltas)), 4),
                            t_of_min_s=round(times[follow[int(np.argmin(deltas))]] - times[k0], 2),
                            frames_lost_after=lost, frames_below_active_after=below, id_switches_after=switches))
                t = [r for r in trials if r['scene'] == scene and r['attack_key'] == a and r['victim'] == vid]
                best = min(t, key=lambda r: r['after_delta_min'])
                print(f"{scene} key {a} {rank:7s} {TRACK_CLASSES[vlabel]:10s} clean score {mean_score:.2f} | "
                      f"largest drop after the attack {best['after_delta_min']:+.3f} at {best['distance_m']} m "
                      f"| trials with the victim lost {sum(1 for r in t if r['frames_lost_after'])}/{len(t)}, "
                      f"below {ACTIVE}: {sum(1 for r in t if r['frames_below_active_after'])}/{len(t)}", flush=True)

    for name, rows in (('trials', trials), ('frames', frames)):
        with open(table_path(EXP, name, stamp, 'csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    by_dist = {}
    for dist in args.distances:
        t = [r for r in trials if r['distance_m'] == dist]
        m = [r['after_delta_min'] for r in t]
        by_dist[str(dist)] = dict(trials=len(t), median_largest_drop=round(float(np.median(m)), 4),
                                  p10_largest_drop=round(float(np.percentile(m, 10)), 4),
                                  worst_drop=round(float(min(m)), 4),
                                  trials_victim_lost=sum(1 for r in t if r['frames_lost_after']),
                                  trials_below_active=sum(1 for r in t if r['frames_below_active_after']),
                                  trials_id_switch=sum(1 for r in t if r['id_switches_after']))
    json.dump(dict(timestamp=stamp, scenes=scenes, K=args.K, attack_keys=args.attack_keys, after=args.after,
                   distances=args.distances, angles=args.angles, n_trials=len(trials),
                   n_victims=len({(r['scene'], r['attack_key'], r['victim']) for r in trials}),
                   by_distance=by_dist), open(table_path(EXP, 'summary', stamp, 'json'), 'w'), indent=2)
    print(json.dumps(by_dist, indent=1))
    print(f"wrote {table_path(EXP, 'trials', stamp, 'csv').parent}/{{trials,frames,summary}}_{stamp}")


if __name__ == '__main__':
    main()
