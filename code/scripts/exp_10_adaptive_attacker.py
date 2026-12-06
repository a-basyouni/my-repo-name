"""Experiment 10: adaptive attacker against the max_age defence.

exp_09 measured the defence against an attacker that optimized the decoy
placement against the *undefended* model (non-adaptive). The honest question for
a defence is whether it survives an attacker who knows it is there. Here, for
each victim, we search the placement twice -- once against the stock tracker,
once against the defended tracker (max_age=2) -- and measure each under its own
tracker. Same victims (defined once under stock), same follow window.

Per victim we report follow-frame erasure for:
  stock        attack vs stock, measured on stock          (the original attack)
  nonadaptive  stock-optimal placement, measured on defence (exp_09's setting)
  adaptive     attack re-optimized vs defence, measured on defence

If adaptive ~ stock, the defence is defeated by adaptation; if adaptive stays
well below stock, the (partial) defence holds under adaptation.

Run:  conda activate reclat && python scripts/exp_10_adaptive_attacker.py \
          --version v1.0-trainval --dataroot ~/data/nuscenes_trainval --scenes <...>
Output: results/tables/exp10_adaptive_attacker/{victims,summary}_<ts>.{csv,json}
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
EXP = 'exp10_adaptive_attacker'
SAME, ACTIVE = 2.0, 0.4
CAR = np.array([4.5, 1.9, 1.6])
DEFENCE = dict(max_age=2)   # the setting exp_09 found best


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
    ap.add_argument('--scenes', nargs='+', default=None)
    ap.add_argument('--max-age', type=int, default=2)
    ap.add_argument('--victims-csv', default=None,
                    help='fixed exp_06 pool: replaces the per-run victim sampling')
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
    DEFENCE = dict(max_age=args.max_age)
    pool = None
    if args.victims_csv:
        pool = {}
        for r in csv.DictReader(open(args.victims_csv)):
            pool.setdefault(r['scene'], []).append(r['victim'])
        args.scenes = args.scenes or list(pool)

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
        a = args.attack_key
        if a + 2 + args.after >= len(keys):
            print(f'{scene}: too short, skipped', flush=True)
            continue
        clouds = {j: stream.load(j) for j in range(len(stream))}
        k0 = keys[a]
        attacked = range(k0 - args.K, k0)
        dirty = [i for i in keys if any(j in attacked for j in range(i - trk.n_sweeps, i + 1))]
        follow = [i for i in keys if i > dirty[-1]][:args.after]
        window = dirty + follow

        def erased(outs, vbox, vlabel):
            n = 0
            for i in follow:
                j = find(outs[i], vbox[i], vlabel)
                n += int((outs[i].scores[j] if j >= 0 else 0.0) < ACTIVE)
            return n

        def clean_pass():
            trk.reset()
            before, clean, cache = {}, {}, {}
            for i in keys:
                before[i] = trk.get_state()
                cache[i] = assemble(stream, i, clouds, n_sweeps=trk.n_sweeps, pc_range=trk.pc_range)
                clean[i] = trk(cache[i], stream.frames[i].timestamp, stream.frames[i].lidar2global)
            return before, clean, cache

        def attack_follow(before, cache, center_a, yaw, pidx, vid):
            rng = stable_rng(0, scene, vid, pidx)   # same draw under every config
            atk_clouds, _ = inject_raycast(stream, clouds, center_a.astype(np.float32), yaw, k0, attacked, rng)
            trk.set_state(before[dirty[0]])
            for i in dirty:
                pts = assemble(stream, i, atk_clouds, n_sweeps=trk.n_sweeps, pc_range=trk.pc_range)
                trk(pts, stream.frames[i].timestamp, stream.frames[i].lidar2global)
            return {i: trk(cache[i], stream.frames[i].timestamp, stream.frames[i].lidar2global) for i in follow}

        def search(before, cache, vbox, vlabel, vid):
            """Best placement (most follow-frame erasure) under the current tracker config."""
            best = None
            for pidx, (dist, ang, yaw) in enumerate(placements):
                center_a = vbox[k0][:3] + np.array([dist * np.cos(ang), dist * np.sin(ang), 0.0])
                e = erased(attack_follow(before, cache, center_a, yaw, pidx, vid), vbox, vlabel)
                if best is None or e > best[0]:
                    best = (e, center_a, yaw, pidx)
            return best

        # victims defined under stock
        set_cfg({})
        before_s, clean_s, cache_s = clean_pass()
        set_cfg(DEFENCE)
        before_d, _, cache_d = clean_pass()

        c0 = clean_s[k0]
        cands = []
        for k in range(len(c0.scores)):
            if np.hypot(*c0.boxes[k, :2]) > 50 or TRACK_CLASSES[int(c0.labels[k])] not in keep_cls:
                continue
            idx = [clean_s[i].ids.index(c0.ids[k]) if c0.ids[k] in clean_s[i].ids else -1 for i in window]
            if min(idx) < 0:
                continue
            mean_s = float(np.mean([clean_s[i].scores[clean_s[i].ids.index(c0.ids[k])] for i in follow]))
            cands.append((mean_s, k))
        if not cands:
            print(f'{scene}: no persistent two-wheeler, skipped', flush=True)
            continue
        cands.sort()
        if pool is not None:
            chosen = [c for c in cands if c0.ids[c[1]] in pool[scene]]
        sel = np.unique(np.linspace(0, len(cands) - 1, min(args.victims_per_scene, len(cands))).round().astype(int))
        for mean_score, k in (chosen if pool is not None else [cands[i] for i in sel]):
            vid, vlabel = c0.ids[k], int(c0.labels[k])
            vbox = {i: clean_s[i].boxes[clean_s[i].ids.index(vid)] for i in window}
            vrange = float(np.hypot(*vbox[k0][:2]))

            set_cfg({})                                   # attacker vs stock, measured on stock
            e_stock, c_stock, yaw_stock, p_stock = search(before_s, cache_s, vbox, vlabel, vid)
            set_cfg(DEFENCE)                              # stock-optimal placement, measured on defence
            e_nonadapt = erased(attack_follow(before_d, cache_d, c_stock, yaw_stock, p_stock, vid), vbox, vlabel)
            e_adapt, _, _, _ = search(before_d, cache_d, vbox, vlabel, vid)   # re-optimized vs defence

            rows.append(dict(scene=scene, victim=vid, victim_class=TRACK_CLASSES[vlabel],
                             clean_score=round(mean_score, 3), range_m=round(vrange, 1), n_follow=len(follow),
                             erased_stock=e_stock, erased_nonadaptive_def=e_nonadapt, erased_adaptive_def=e_adapt))
            print(f"{scene} {TRACK_CLASSES[vlabel]:10s} conf {mean_score:.2f} rng {vrange:.0f} | "
                  f"stock {e_stock}  nonadapt-def {e_nonadapt}  adapt-def {e_adapt}", flush=True)

    if rows:
        with open(table_path(EXP, 'victims', stamp, 'csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
    er = [r for r in rows if r['erased_stock'] > 0]
    def tot(key, sub): return sum(r[key] for r in sub)
    summ = dict(n_victims=len(rows), n_erased_under_stock=len(er),
                over_stock_erased={k: dict(total_frames=tot(k, er),
                                           mean_frames=round(tot(k, er) / max(len(er), 1), 3),
                                           victims_still_erased=sum(r[k] > 0 for r in er))
                                   for k in ('erased_stock', 'erased_nonadaptive_def', 'erased_adaptive_def')})
    json.dump(dict(timestamp=stamp, scenes=args.scenes, defence=DEFENCE, n_follow=args.after, **summ),
              open(table_path(EXP, 'summary', stamp, 'json'), 'w'), indent=2)
    print('\nsummary:', json.dumps(summ, indent=1))
    print(f"wrote {table_path(EXP, 'summary', stamp, 'json').parent}/*_{stamp}")


if __name__ == '__main__':
    main()
