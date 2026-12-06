"""Experiment 13: carried-state causal control.

The CenterPoint comparison changes both the detector and the tracker, so it does
not isolate the carried query state as the cause of JDT3D's residual erasure.
Here we hold the model fixed and intervene only on the state carried into the
clean follow frames. For each erased victim we run the attack through the dirty
frames to corrupt the state, then measure the victim on the identical clean
follow inputs under three conditions:

  A attacked    keep the attacked carried state (reproduces the erasure)
  B clean-swap  swap in the clean-run carried state at the follow start
  C reset       reset the tracker (drop all carried state -> re-detect)

If B and C recover the victim while A does not, the attacked carried state, not
the clean input, is the cause. The erasure metric is object-level: a victim is
erased on a frame iff no output box of its class scores >= 0.4 within 2 m of it.

Run:  conda activate reclat && python scripts/exp_13_causal_control.py \
          --version v1.0-trainval --dataroot ~/data/nuscenes_trainval \
          --scenes scene-0969 scene-0926 scene-0916
Output: results/tables/exp13_causal_control/{victims,summary}_<ts>.{csv,json}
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
EXP = 'exp13_causal_control'
SAME, ACTIVE = 2.0, 0.4
CAR = np.array([4.5, 1.9, 1.6])


def find(out, box, label):
    if not len(out.scores):
        return -1
    d = np.linalg.norm(out.boxes[:, :2] - box[:2], axis=1)
    d[out.labels != label] = 9e9
    k = int(d.argmin())
    return k if d[k] < SAME else -1


def inject_raycast(stream, clouds, center_a, yaw_a, anchor, attacked, rng):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenes', nargs='+', default=['scene-0969', 'scene-0926', 'scene-0916'])
    ap.add_argument('--K', type=int, default=10)
    ap.add_argument('--attack-key', type=int, default=16)
    ap.add_argument('--after', type=int, default=6)
    ap.add_argument('--victims-per-scene', type=int, default=6)
    ap.add_argument('--distances', type=float, nargs='+', default=[0.0, 1.5, 3.0])
    ap.add_argument('--angles', type=int, default=4)
    ap.add_argument('--yaws', type=int, default=1)
    ap.add_argument('--dataroot', default=DATAROOT)
    ap.add_argument('--version', default='v1.0-mini')
    args = ap.parse_args()
    keep = {'motorcycle', 'bicycle'}

    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    names = [s['name'] for s in nusc.scene]
    trk = JDT3DTracker()
    rng = np.random.default_rng(0)
    stamp, rows = timestamp(), []

    placements = []
    for dist in args.distances:
        bearings = [0.0] if dist == 0 else [2 * np.pi * k / args.angles for k in range(args.angles)]
        for ang in bearings:
            for yn in range(args.yaws):
                placements.append((dist, ang, np.pi * yn / max(args.yaws, 1)))

    for scene in args.scenes:
        stream = SceneStream(nusc, names.index(scene))
        keys = [i for i, f in enumerate(stream.frames) if f.is_key_frame and i >= trk.n_sweeps]
        a = args.attack_key
        if a + 2 + args.after >= len(keys):
            continue
        clouds = {j: stream.load(j) for j in range(len(stream))}
        k0 = keys[a]
        attacked = range(k0 - args.K, k0)
        dirty = [i for i in keys if any(j in attacked for j in range(i - trk.n_sweeps, i + 1))]
        follow = [i for i in keys if i > dirty[-1]][:args.after]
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

        # clean run: states before each key frame + clean outputs
        trk.reset()
        before, clean = {}, {}
        for i in keys:
            before[i] = trk.get_state()
            clean[i] = step(clouds, i, True)

        c0 = clean[k0]
        cands = []
        for k in range(len(c0.scores)):
            if np.hypot(*c0.boxes[k, :2]) > 50 or TRACK_CLASSES[int(c0.labels[k])] not in keep:
                continue
            if any(c0.ids[k] not in clean[i].ids for i in follow):
                continue
            mean_s = float(np.mean([clean[i].scores[clean[i].ids.index(c0.ids[k])] for i in follow]))
            cands.append((mean_s, k))
        if not cands:
            continue
        cands.sort()
        sel = np.unique(np.linspace(0, len(cands) - 1, min(args.victims_per_scene, len(cands))).round().astype(int))

        def erased_on_follow(vbox, vlabel, vscore):
            lost = below = 0
            for i in follow:
                out = step(clouds, i, True)
                j = find(out, vbox[i], vlabel)
                s = float(out.scores[j]) if j >= 0 else 0.0
                lost += int(j < 0)
                below += int(s < ACTIVE <= vscore[i])
            return below, lost

        for mean_score, k in [cands[i] for i in sel]:
            vid, vlabel = c0.ids[k], int(c0.labels[k])
            vbox = {i: clean[i].boxes[clean[i].ids.index(vid)] for i in keys if vid in clean[i].ids}
            vscore = {i: float(clean[i].scores[clean[i].ids.index(vid)]) for i in follow}
            if any(i not in vbox for i in follow):
                continue
            vrange = float(np.hypot(*vbox[k0][:2]))

            # find a placement that erases the victim under condition A (attacked state)
            best = None
            for dist, ang, yaw in placements:
                center_a = vbox[k0][:3] + np.array([dist * np.cos(ang), dist * np.sin(ang), 0.0])
                atk_clouds, _ = inject_raycast(stream, clouds, center_a.astype(np.float32), yaw, k0, attacked, rng)
                trk.set_state(before[dirty[0]])
                for i in dirty:
                    step(atk_clouds, i, False)
                belowA, lostA = erased_on_follow(vbox, vlabel, vscore)
                if best is None or belowA > best[0]:
                    best = (belowA, lostA, center_a, yaw)
            belowA, lostA, center_a, yaw = best
            if belowA == 0:
                continue   # only study victims the attack erases

            # condition B: clean-run carried state swapped in at the follow start
            atk_clouds, _ = inject_raycast(stream, clouds, center_a.astype(np.float32), yaw, k0, attacked, rng)
            trk.set_state(before[dirty[0]])
            for i in dirty:
                step(atk_clouds, i, False)
            trk.set_state(before[follow[0]])            # swap in clean state
            belowB, lostB = erased_on_follow(vbox, vlabel, vscore)

            # condition C: reset all carried state (re-detect)
            trk.set_state(before[dirty[0]])
            for i in dirty:
                step(atk_clouds, i, False)
            trk.reset()                                 # drop carried state
            belowC, lostC = erased_on_follow(vbox, vlabel, vscore)

            rows.append(dict(scene=scene, victim=vid, victim_class=TRACK_CLASSES[vlabel],
                             clean_score=round(mean_score, 3), range_m=round(vrange, 1),
                             attacked_below=belowA, attacked_lost=lostA,
                             cleanswap_below=belowB, cleanswap_lost=lostB,
                             reset_below=belowC, reset_lost=lostC))
            print(f"{scene} {TRACK_CLASSES[vlabel]:10s} conf {mean_score:.2f} | "
                  f"attacked {belowA}  clean-swap {belowB}  reset {belowC}", flush=True)

    if rows:
        with open(table_path(EXP, 'victims', stamp, 'csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    agg = dict(n=len(rows),
               mean_attacked=round(float(np.mean([r['attacked_below'] for r in rows])), 2) if rows else 0,
               mean_cleanswap=round(float(np.mean([r['cleanswap_below'] for r in rows])), 2) if rows else 0,
               mean_reset=round(float(np.mean([r['reset_below'] for r in rows])), 2) if rows else 0,
               victims_erased_attacked=sum(r['attacked_below'] > 0 for r in rows),
               victims_erased_cleanswap=sum(r['cleanswap_below'] > 0 for r in rows),
               victims_erased_reset=sum(r['reset_below'] > 0 for r in rows))
    json.dump(dict(timestamp=stamp, scenes=args.scenes, **agg),
              open(table_path(EXP, 'summary', stamp, 'json'), 'w'), indent=2)
    print('\nsummary:', json.dumps(agg, indent=1))
    print(f"wrote {table_path(EXP, 'summary', stamp, 'json').parent}/*_{stamp}")


if __name__ == '__main__':
    main()
