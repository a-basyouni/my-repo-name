"""Experiment 9: victim-matched defence comparison on JDT3D.

The Step 30 sweep ranked defences on *unmatched* victims (each run re-sampled).
Here the comparison is matched: victims and the attack placement are fixed once
under the stock tracker, then the identical attack is replayed under each defence
setting and the same victims (by position) are measured. The attacker optimizes
against the undefended model (a non-adaptive attacker; the adaptive case is a
separate experiment).

Per victim we report, for each config, how many of the clean follow frames the
victim is driven below the 0.4 reporting threshold (erased) and lost from the
output. Config `stock` reproduces the attack; the defences should shrink it.

Defence levers (reclat.jdt3d): max_age caps how long an inactive query coasts
(stock jdt3d_f3 = 7); support_radius drops a coasting query with <3 LiDAR points
within that radius of its box centre.

Run:  conda activate reclat && python scripts/exp_09_defence_matched.py \
          --version v1.0-trainval --dataroot ~/data/nuscenes_trainval \
          --scenes scene-0969 scene-0926 scene-0916
Output: results/tables/exp09_defence_matched/{victims,summary}_<ts>.{csv,json}
"""
import argparse
import csv
import hashlib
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
EXP = 'exp09_defence_matched'
SAME = 2.0
ACTIVE = 0.4
CAR = np.array([4.5, 1.9, 1.6])
# (name, tracker kwargs) -- stock first; it defines victims and the best placement
CONFIGS = [('stock', {}), ('max_age=1', dict(max_age=1)), ('max_age=2', dict(max_age=2)),
           ('max_age=3', dict(max_age=3)), ('point_support_r2', dict(support_radius=2.0))]


def stable_rng(*parts):
    h = hashlib.sha256('|'.join(str(p) for p in parts).encode()).hexdigest()
    return np.random.default_rng(int(h[:16], 16))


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
    ap.add_argument('--victim-classes', nargs='+', default=['motorcycle', 'bicycle'])
    ap.add_argument('--distances', type=float, nargs='+', default=[0.0, 1.5, 3.0])
    ap.add_argument('--angles', type=int, default=6)
    ap.add_argument('--yaws', type=int, default=3)
    ap.add_argument('--dataroot', default=DATAROOT)
    ap.add_argument('--version', default='v1.0-mini')
    args = ap.parse_args()
    keep_cls = set(args.victim_classes)

    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    names = [s['name'] for s in nusc.scene]
    trk = JDT3DTracker()
    stamp, rows = timestamp(), []

    placements = []
    for dist in args.distances:
        bearings = [0.0] if dist == 0 else [2 * np.pi * n / args.angles for n in range(args.angles)]
        for ang in bearings:
            for yn in range(args.yaws):
                placements.append((dist, ang, np.pi * yn / args.yaws))

    def set_cfg(cfg):
        # always explicit: None would leave the previous config's value in the runtime tracker
        trk.max_age = cfg.get('max_age', 7)
        trk.support_radius = cfg.get('support_radius', 0.0)

    for scene in args.scenes:
        stream = SceneStream(nusc, names.index(scene))
        keys = [i for i, f in enumerate(stream.frames) if f.is_key_frame and i >= trk.n_sweeps]
        clouds = {j: stream.load(j) for j in range(len(stream))}
        a = args.attack_key
        if a + 2 + args.after >= len(keys):
            print(f'{scene}: too short, skipped', flush=True)
            continue
        k0 = keys[a]
        attacked = range(k0 - args.K, k0)
        dirty = [i for i in keys if any(j in attacked for j in range(i - trk.n_sweeps, i + 1))]
        follow = [i for i in keys if i > dirty[-1]][:args.after]
        window = dirty + follow

        def erased(outs, vbox, vlabel):
            """How many follow frames the victim is below the reporting threshold (or lost)."""
            n = 0
            for i in follow:
                j = find(outs[i], vbox[i], vlabel)
                n += int((outs[i].scores[j] if j >= 0 else 0.0) < ACTIVE)
            return n

        def clean_pass():
            """Run the clean sequence under the current config; return before-states + clean tracks."""
            trk.reset()
            before, clean = {}, {}
            cache = {}
            for i in keys:
                before[i] = trk.get_state()
                if i not in cache:
                    cache[i] = assemble(stream, i, clouds, n_sweeps=trk.n_sweeps, pc_range=trk.pc_range)
                clean[i] = trk(cache[i], stream.frames[i].timestamp, stream.frames[i].lidar2global)
            return before, clean, cache

        def attack_follow(before, clean_cache, center_a, yaw, pidx, vid):
            """Replay the attack at one placement; return follow-frame victim measurements keyed by vid."""
            rng = stable_rng(0, scene, vid, pidx)   # identical decoy under every config
            atk_clouds, _ = inject_raycast(stream, clouds, center_a.astype(np.float32), yaw, k0, attacked, rng)
            trk.set_state(before[dirty[0]])
            for i in dirty:
                pts = assemble(stream, i, atk_clouds, n_sweeps=trk.n_sweeps, pc_range=trk.pc_range)
                trk(pts, stream.frames[i].timestamp, stream.frames[i].lidar2global)
            outs = {}
            for i in follow:
                outs[i] = trk(clean_cache[i], stream.frames[i].timestamp, stream.frames[i].lidar2global)
            return outs

        # ---- stock pass: define victims, their positions, and the best placement ----
        set_cfg({})
        before0, clean0, cache0 = clean_pass()
        c0 = clean0[k0]
        cands = []
        for k in range(len(c0.scores)):
            if np.hypot(*c0.boxes[k, :2]) > 50 or TRACK_CLASSES[int(c0.labels[k])] not in keep_cls:
                continue
            idx = [clean0[i].ids.index(c0.ids[k]) if c0.ids[k] in clean0[i].ids else -1 for i in window]
            if min(idx) < 0:
                continue
            mean_s = float(np.mean([clean0[i].scores[clean0[i].ids.index(c0.ids[k])] for i in follow]))
            cands.append((mean_s, k))
        if not cands:
            print(f'{scene}: no persistent two-wheeler, skipped', flush=True)
            continue
        cands.sort()
        sel = np.unique(np.linspace(0, len(cands) - 1, min(args.victims_per_scene, len(cands))).round().astype(int))
        victims = []
        for mean_score, k in [cands[i] for i in sel]:
            vid, vlabel = c0.ids[k], int(c0.labels[k])
            vbox = {i: clean0[i].boxes[clean0[i].ids.index(vid)] for i in window}
            vrange = float(np.hypot(*vbox[k0][:2]))
            # search placements (attacker vs stock), keep the one with the most follow-frame erasure
            best = None
            for pidx, (dist, ang, yaw) in enumerate(placements):
                center_a = vbox[k0][:3] + np.array([dist * np.cos(ang), dist * np.sin(ang), 0.0])
                outs = attack_follow(before0, cache0, center_a, yaw, pidx, vid)
                below = erased(outs, vbox, vlabel)
                if best is None or below > best[0]:
                    best = (below, center_a, yaw, dist, pidx)
            victims.append(dict(vid=vid, vlabel=vlabel, vbox=vbox, vrange=vrange,
                                mean_score=mean_score, center_a=best[1], yaw=best[2], dist=best[3], pidx=best[4],
                                stock_below=best[0]))
            print(f"{scene} {TRACK_CLASSES[vlabel]:10s} clean {mean_score:.2f} range {vrange:.0f} m | "
                  f"stock erased {best[0]}/{len(follow)} at {best[3]} m", flush=True)

        # ---- replay the fixed attack under each config, measuring the same victims ----
        per_cfg = {v['vid']: {'stock': v['stock_below']} for v in victims}
        for name, cfg in CONFIGS[1:]:
            set_cfg(cfg)
            beforeC, _, cacheC = clean_pass()
            for v in victims:
                outs = attack_follow(beforeC, cacheC, v['center_a'], v['yaw'], v['pidx'], v['vid'])
                per_cfg[v['vid']][name] = erased(outs, v['vbox'], v['vlabel'])

        for v in victims:
            row = dict(scene=scene, victim=v['vid'], victim_class=TRACK_CLASSES[v['vlabel']],
                       clean_score=round(v['mean_score'], 3), range_m=round(v['vrange'], 1),
                       dist_m=v['dist'], n_follow=len(follow))
            for name, _ in CONFIGS:
                row[f'erased_{name}'] = per_cfg[v['vid']][name]
            rows.append(row)

    if rows:
        with open(table_path(EXP, 'victims', stamp, 'csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
    # summary: mean erased frames + #victims still erased, per config
    summ = {}
    for name, _ in CONFIGS:
        col = [r[f'erased_{name}'] for r in rows]
        summ[name] = dict(victims=len(col), mean_erased_frames=round(float(np.mean(col)), 3) if col else 0,
                          max_erased_frames=max(col) if col else 0,
                          victims_still_erased=sum(c > 0 for c in col))
    json.dump(dict(timestamp=stamp, scenes=args.scenes, n_follow=args.after, configs=[c[0] for c in CONFIGS],
                   by_config=summ), open(table_path(EXP, 'summary', stamp, 'json'), 'w'), indent=2)
    print('\nby config:', json.dumps(summ, indent=1))
    print(f"wrote {table_path(EXP, 'summary', stamp, 'json').parent}/*_{stamp}")


if __name__ == '__main__':
    main()
