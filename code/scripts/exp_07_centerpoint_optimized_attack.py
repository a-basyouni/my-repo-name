"""Experiment 7: the exp_06 optimized ray-constrained attack, second model.

Same attack as exp_06 (ray-constrained car-box decoy, black-box placement search,
victims sampled across the clean-confidence range), but the victim is now a
CenterPoint detector + greedy velocity tracker (reclat.model + reclat.tracker) —
a tracking-by-detection pipeline, the natural contrast to JDT3D's end-to-end
query tracker.

Why the contrast matters: JDT3D carries an object query frame-to-frame and
re-scores it, and only reports it while that fresh score >= 0.4, so corrupting
the carried query erases the object on later clean frames. CenterPoint keeps no
learned per-object state: it re-runs the detector every frame and the greedy
tracker tracks every detection regardless of score. So once the input is clean
again the detector re-finds the real object immediately. This experiment
measures whether the decoy can still suppress a two-wheeler *after* the attack
ends, and separates two windows:
  dirty  key frames whose 10-sweep point stack still contains injected sweeps
         (the point-buffer lingering effect)
  follow key frames with fully clean input (pure tracker-state effect — the
         exp_06-comparable measurement)

If CenterPoint recovers the moment the input is clean (follow), while JDT3D does
not, that is a mechanism result: the vulnerability is specific to carried-and-
rescored query state, not tracking in general.

Run:  conda activate reclat && python scripts/exp_07_centerpoint_optimized_attack.py \
          --version v1.0-trainval --dataroot ~/data/nuscenes_trainval \
          --victim-classes motorcycle bicycle --scenes all
Output: results/tables/exp07_centerpoint_optimized_attack/{victims,trials,summary}_<ts>.{csv,json}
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
from reclat.model import CLASSES, Detector  # noqa: E402
from reclat.paths import table_path, timestamp  # noqa: E402
from reclat.raycast import SensorModel, cast_box, occlude, realistic_budget  # noqa: E402
from reclat.tracker import TRACKING_NAMES, Tracker  # noqa: E402

DATAROOT = '/home/abdallah/data/nuscenes'
EXP = 'exp07_centerpoint_optimized_attack'
N_SWEEPS = 9                      # assemble default: a 10-sweep stack
SAME = 2.0                        # a same-class active track this close is the victim
NEAR = 2.5                        # a track this close to the decoy centre is a decoy track
CAR = np.array([4.5, 1.9, 1.6])   # decoy box (l, w, h), same as exp_06


def to_global(stream, i, det):
    """Detector boxes -> (centres, velocities) in the global frame, (N, 2) each."""
    T = stream.frames[i].lidar2global
    xy = det.boxes[:, :3] @ T[:3, :3].T + T[:3, 3]
    v = np.concatenate([det.boxes[:, 7:9], np.zeros((len(det.scores), 1))], axis=1) @ T[:3, :3].T
    return xy[:, :2], v[:, :2]


def inject_raycast(stream, clouds, center_a, yaw_a, anchor, attacked, rng):
    """Inject a ray-cast car-box fixed in the world into each attacked sweep.

    Identical to exp_06: the box pose is given in the anchor frame, transformed
    into each sweep, cast under that sweep's own sensor model, capped at the
    realistic per-range return budget, and points behind it occluded.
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
            out[j] = occlude(np.concatenate([clouds[j], ph]), ph, sensor.az_step)
    return out, centers


def nearest_active(tracks, ct, name):
    """Index of the nearest active same-class track within SAME of ct, else -1."""
    best, bi = SAME, -1
    for k, t in enumerate(tracks):
        if t.active and t.name == name:
            d = float(np.linalg.norm(t.ct - ct))
            if d < best:
                best, bi = d, k
    return bi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenes', nargs='+', default=['scene-0103'], help="scene names, or 'all'")
    ap.add_argument('--K', type=int, default=10)
    ap.add_argument('--attack-keys', type=int, nargs='+', default=[16])
    ap.add_argument('--after', type=int, default=6, help='clean key frames to follow')
    ap.add_argument('--victims-per-scene', type=int, default=4)
    ap.add_argument('--distances', type=float, nargs='+', default=[0.0, 1.5, 3.0])
    ap.add_argument('--angles', type=int, default=6)
    ap.add_argument('--yaws', type=int, default=3)
    ap.add_argument('--max-age', type=int, default=3, help='tracker coasting, published default')
    ap.add_argument('--dataroot', default=DATAROOT)
    ap.add_argument('--version', default='v1.0-mini')
    ap.add_argument('--victim-classes', nargs='+', default=['motorcycle', 'bicycle'])
    args = ap.parse_args()
    keep_cls = set(args.victim_classes)

    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    names = [s['name'] for s in nusc.scene]
    scenes = names if args.scenes == ['all'] else args.scenes
    det = Detector()
    rng = np.random.default_rng(0)
    stamp, victims, trials = timestamp(), [], []

    placements = []
    for dist in args.distances:
        bearings = [0.0] if dist == 0 else [2 * np.pi * n / args.angles for n in range(args.angles)]
        for ang in bearings:
            for yn in range(args.yaws):
                placements.append((dist, ang, np.pi * yn / args.yaws))

    for scene in scenes:
        stream = SceneStream(nusc, names.index(scene))
        keys = [i for i, f in enumerate(stream.frames) if f.is_key_frame and i >= N_SWEEPS]
        clouds = {j: stream.load(j) for j in range(len(stream))}
        times = [f.timestamp for f in stream.frames]

        # clean detector output per key frame is independent of any placement, so cache it
        clean_det = {i: det(assemble(stream, i, clouds)) for i in keys}

        trk = Tracker(args.max_age)
        before, clean_tracks = {}, {}
        for i in keys:
            before[i] = trk.get_state()
            ct, v = to_global(stream, i, clean_det[i])
            clean_tracks[i] = {t.id: t for t in trk.step(ct, v, clean_det[i].scores,
                                                         clean_det[i].labels, times[i]) if t.active}

        for a in args.attack_keys:
            if a + 2 + args.after >= len(keys):
                continue
            k0 = keys[a]
            attacked = range(k0 - args.K, k0)
            dirty = [i for i in keys if any(j in attacked for j in range(i - N_SWEEPS, i + 1))]
            follow = [i for i in keys if i > dirty[-1]][:args.after]
            window = dirty + follow

            # victims: two-wheeler tracks active in every window frame, within 50 m at k0
            # detector boxes at k0 in global frame, to recover each victim's 3D LiDAR-frame centre
            k0_gxy, _ = to_global(stream, k0, clean_det[k0])
            cands = []
            for vid, t0 in clean_tracks[k0].items():
                if t0.name not in keep_cls:
                    continue
                if any(vid not in clean_tracks[i] for i in window):
                    continue
                mean_s = float(np.mean([clean_tracks[i][vid].score for i in follow]))
                cands.append((mean_s, vid))
            if not cands:
                print(f'{scene} key {a}: no persistent two-wheeler track, skipped', flush=True)
                continue
            cands.sort()
            sel = np.unique(np.linspace(0, len(cands) - 1,
                                        min(args.victims_per_scene, len(cands))).round().astype(int))
            picks = [cands[i] for i in sel]

            for mean_score, vid in picks:
                vname = clean_tracks[k0][vid].name
                vct = {i: clean_tracks[i][vid].ct for i in window}        # global centre per frame
                vscore = {i: float(clean_tracks[i][vid].score) for i in window}
                # the victim's 3D centre in the k0 LiDAR frame = its matching clean detection box
                dgl = np.linalg.norm(k0_gxy - vct[k0], axis=1)
                same = np.array([CLASSES[l] == vname for l in clean_det[k0].labels])
                dgl[~same] = 9e9
                v_lidar0 = clean_det[k0].boxes[int(dgl.argmin())][:3].astype(np.float64)
                vrange = float(np.hypot(v_lidar0[0], v_lidar0[1]))
                if vrange > 50:
                    continue

                for dist, ang, yaw in placements:
                    center_a = v_lidar0 + np.array([dist * np.cos(ang), dist * np.sin(ang), 0.0])
                    atk_clouds, _ = inject_raycast(stream, clouds, center_a.astype(np.float32),
                                                   yaw, k0, attacked, rng)
                    trk.set_state(before[dirty[0]])
                    # dirty frames: injected input (attack + lingering point buffer)
                    lost_dirty = 0
                    for i in dirty:
                        pts = assemble(stream, i, atk_clouds)
                        d = det(pts)
                        ct, v = to_global(stream, i, d)
                        tracks = trk.step(ct, v, d.scores, d.labels, times[i])
                        lost_dirty += int(nearest_active(tracks, vct[i], vname) < 0)
                    # follow frames: fully clean input (pure tracker-state effect)
                    lost, below_proxy, min_s, ids_seen, deltas = 0, 0, 1.0, [], []
                    for i in follow:
                        ct, v = to_global(stream, i, clean_det[i])
                        tracks = trk.step(ct, v, clean_det[i].scores, clean_det[i].labels, times[i])
                        j = nearest_active(tracks, vct[i], vname)
                        s = float(tracks[j].score) if j >= 0 else 0.0
                        min_s = min(min_s, s)
                        deltas.append(s - vscore[i])
                        lost += int(j < 0)
                        if j >= 0:
                            ids_seen.append(tracks[j].id)
                    switches = sum(1 for x, y in zip(ids_seen, ids_seen[1:]) if x != y)
                    tr = dict(scene=scene, attack_key=a, victim=vid, victim_class=vname,
                              victim_clean_mean_score=round(mean_score, 4), victim_range_m=round(vrange, 1),
                              distance_m=dist, angle_deg=round(np.degrees(ang)), yaw_deg=round(np.degrees(yaw)),
                              after_delta_min=round(float(min(deltas)), 4),
                              victim_min_score_after=round(min_s, 4),
                              frames_lost_after=lost, frames_lost_dirty=lost_dirty,
                              id_switches_after=switches)
                    trials.append(tr)
                # best = most follow frames lost, tie-broken by largest score drop
                vtrials = [t for t in trials if t['victim'] == vid and t['scene'] == scene
                           and t['attack_key'] == a]
                b = max(vtrials, key=lambda t: (t['frames_lost_after'], -t['after_delta_min']))
                victims.append(dict(scene=scene, attack_key=a, victim=vid, victim_class=vname,
                                    victim_clean_mean_score=round(mean_score, 4), victim_range_m=round(vrange, 1),
                                    n_placements=len(placements),
                                    best_after_delta_min=b['after_delta_min'],
                                    best_victim_min_score_after=b['victim_min_score_after'],
                                    best_distance_m=b['distance_m'], best_angle_deg=b['angle_deg'],
                                    best_yaw_deg=b['yaw_deg'],
                                    best_frames_lost=b['frames_lost_after'],
                                    best_frames_lost_dirty=max(t['frames_lost_dirty'] for t in trials
                                                               if t['victim'] == vid and t['scene'] == scene
                                                               and t['attack_key'] == a),
                                    best_id_switches=b['id_switches_after'],
                                    ever_lost_after=int(any(t['frames_lost_after'] > 0 for t in trials
                                                            if t['victim'] == vid and t['scene'] == scene
                                                            and t['attack_key'] == a))))
                print(f"{scene} key {a} {vname:10s} clean {mean_score:.2f} range {vrange:.0f} m | "
                      f"best follow-lost {b['frames_lost_after']}/{len(follow)} "
                      f"dirty-lost {victims[-1]['best_frames_lost_dirty']}/{len(dirty)} "
                      f"min score {b['victim_min_score_after']:.2f} at {b['distance_m']} m", flush=True)

    for name, rows in (('victims', victims), ('trials', trials)):
        if not rows:
            continue
        with open(table_path(EXP, name, stamp, 'csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    bands = [('<=0.5', 0, 0.5), ('0.5-0.7', 0.5, 0.7), ('0.7-0.9', 0.7, 0.9), ('>0.9', 0.9, 1.01)]
    by_band = {}
    for nm, lo, hi in bands:
        vv = [r for r in victims if lo <= r['victim_clean_mean_score'] < hi]
        if not vv:
            continue
        by_band[nm] = dict(victims=len(vv),
                           victims_lost_after=sum(r['best_frames_lost'] > 0 for r in vv),
                           victims_lost_dirty_only=sum(r['best_frames_lost'] == 0
                                                       and r['best_frames_lost_dirty'] > 0 for r in vv),
                           median_min_score=round(float(np.median([r['best_victim_min_score_after']
                                                                    for r in vv])), 4))
    json.dump(dict(timestamp=stamp, model='centerpoint_detector+greedy_tracker', max_age=args.max_age,
                   scenes=scenes, K=args.K, attack_keys=args.attack_keys, after=args.after,
                   n_placements=len(placements), phantom_box=CAR.tolist(), n_victims=len(victims),
                   n_trials=len(trials), by_score_band=by_band),
              open(table_path(EXP, 'summary', stamp, 'json'), 'w'), indent=2)
    print('\nby clean-score band:', json.dumps(by_band, indent=1))
    print(f"wrote {table_path(EXP, 'summary', stamp, 'json').parent}/*_{stamp}")


if __name__ == '__main__':
    main()
