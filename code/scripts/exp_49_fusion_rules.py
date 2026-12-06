"""exp_49 -- OR vs AND fusion of JDT3D and CenterPoint, every class: clean cost and attack effect.

Clean (150 val scenes): per-class precision / recall / FP per frame of JDT3D (score >= 0.4),
CenterPoint, OR and AND. Same-class matching within 2 m; GT and predictions are cut to the
nuScenes tracking class ranges, GT needs at least one LiDAR point.
Attack (exp_06 pools: 83 two-wheelers, 504 cars and pedestrians): each victim's recorded best
placement, replayed on fresh draws (seeds 1..3), so the rate is not selected on its own draw.
  erased   follow frames where JDT3D drops the victim (exp_06 rule); OR misses if CenterPoint
           also misses it; AND misses if either does.
  and_new  extra clean-input misses AND adds where JDT3D still reports the victim.
  phantom  on dirty frames, a reported car within 2 m of the decoy centre, counted only where no
           GT vehicle lies within 4 m of it (so a real vehicle cannot be mistaken for the decoy)
           and the same system reports no car there on the unattacked input.
Run:  conda activate reclat && python scripts/exp_49_fusion_rules.py
Output: results/tables/exp49_fusion_rules/{trials,summary}_<ts>.{csv,json}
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
from exp_06_jdt3d_optimized_attack import ACTIVE, find, inject_raycast  # noqa: E402
from exp_23_oracle_audit import AFTER, K, stable_rng  # noqa: E402
from reclat.data import SceneStream, assemble  # noqa: E402
from reclat.jdt3d import TRACK_CLASSES, JDT3DTracker  # noqa: E402
from reclat.model import CLASSES, Detector  # noqa: E402
from reclat.paths import table_path, timestamp  # noqa: E402

EXP, RUNS = 'exp49_fusion_rules', ('20261120_124924', '20261126_000300')
CP_TAUS, SEEDS, NEAR = (0.2, 0.3, 0.4), (1, 2, 3), 2.0
RANGE = dict(car=50, truck=50, bus=50, trailer=50, motorcycle=40, bicycle=40, pedestrian=40)


def dist_to(xy, c):
    return float(np.linalg.norm(xy - c, axis=1).min()) if len(xy) else 9e9


def keep_far(a, b):
    """b-boxes farther than NEAR from every a-box."""
    return np.array([p for p in b if dist_to(a, p) >= NEAR]).reshape(-1, 2)


def keep_near(a, b):
    """a-boxes with a b-box within NEAR."""
    return np.array([p for p in a if dist_to(b, p) < NEAR]).reshape(-1, 2)


def count(preds, g):
    used, tp = set(), 0
    for p in preds:
        d = [(float(np.linalg.norm(p - q)), k) for k, q in enumerate(g) if k not in used]
        if d and min(d)[0] < NEAR:
            used.add(min(d)[1]); tp += 1
    return np.array([tp, len(preds) - tp, len(g) - tp])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--version', default='v1.0-trainval')
    ap.add_argument('--dataroot', default='/home/abdallah/data/nuscenes_trainval')
    ap.add_argument('--limit-scenes', type=int, default=0, help='smoke test only')
    args = ap.parse_args()
    from nuscenes.eval.common.utils import quaternion_yaw  # noqa: F401  (devkit present)
    from nuscenes.eval.tracking.utils import category_to_tracking_name
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.splits import val
    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    names = [s['name'] for s in nusc.scene]
    by_scene = {}
    for run in RUNS:
        for r in _csv.DictReader(open(table_path('exp06_jdt3d_optimized_attack', 'victims', run, 'csv'))):
            by_scene.setdefault(r['scene'], []).append(r)
    scenes = list(val)[:args.limit_scenes or None]
    trk, det = JDT3DTracker(), Detector()
    stamp, trials, n_frames = timestamp(), [], 0
    cost = {}

    def jd_xy(o, c):
        m = np.array([TRACK_CLASSES[int(x)] == c for x in o.labels], bool) & (np.asarray(o.scores) >= ACTIVE)
        return np.asarray(o.boxes)[m, :2].reshape(-1, 2)

    def cp_xy(d, c, t):
        m = np.array([CLASSES[int(x)] == c for x in d.labels], bool) & (d.scores >= t)
        return d.boxes[m, :2].reshape(-1, 2)

    for scene in scenes:
        stream = SceneStream(nusc, names.index(scene))
        keys = [i for i, f in enumerate(stream.frames) if f.is_key_frame and i >= trk.n_sweeps]
        clouds = {j: stream.load(j) for j in range(len(stream))}
        jpts, cpc, gts, before, clean = {}, {}, {}, {}, {}
        trk.reset()
        for i in keys:
            f = stream.frames[i]
            jpts[i] = assemble(stream, i, clouds, n_sweeps=trk.n_sweeps, pc_range=trk.pc_range)
            before[i] = trk.get_state()
            clean[i] = trk(jpts[i], f.timestamp, f.lidar2global)
            cpc[i] = det(assemble(stream, i, clouds))
            inv = np.linalg.inv(f.lidar2global)
            samp = nusc.get('sample', nusc.get('sample_data', f.token)['sample_token'])
            gts[i] = []
            for t in samp['anns']:
                an = nusc.get('sample_annotation', t)
                c = category_to_tracking_name(an['category_name'])
                if an['num_lidar_pts'] > 0 and (c or an['category_name'].startswith('vehicle.')):
                    x = inv[:3, :3] @ np.array(an['translation']) + inv[:3, 3]
                    gts[i].append((c, an['category_name'], x[:2]))
            n_frames += 1
            for c in TRACK_CLASSES:
                inr = lambda a: a[np.linalg.norm(a, axis=1) < RANGE[c]] if len(a) else a
                g = inr(np.array([x for cc, _, x in gts[i] if cc == c]).reshape(-1, 2))
                J = inr(jd_xy(clean[i], c))
                sysd = {('jdt3d', 0): J}
                for t in CP_TAUS:
                    C = inr(cp_xy(cpc[i], c, t))
                    sysd[('cp', t)] = C
                    sysd[('or', t)] = np.concatenate([J, keep_far(J, C)])
                    sysd[('and', t)] = keep_near(J, C)
                for (s, t), pred in sysd.items():
                    cost[(c, s, t)] = cost.get((c, s, t), 0) + count(pred, g)

        for r in by_scene.get(scene, []):
            a, vid, vn = int(r['attack_key']), r['victim'], r['victim_class']
            if a >= len(keys):
                continue
            k0 = keys[a]
            attacked = range(k0 - K, k0)
            dirty = [i for i in keys if any(j in attacked for j in range(i - trk.n_sweeps, i + 1))]
            follow = [i for i in keys if i > dirty[-1]][:AFTER]
            if not follow or any(vid not in clean[i].ids for i in [k0] + follow):
                continue
            q = {i: clean[i].ids.index(vid) for i in [k0] + follow}
            box = {i: clean[i].boxes[q[i]] for i in q}
            vl = int(clean[k0].labels[q[k0]])
            vs = {i: float(clean[i].scores[q[i]]) for i in follow}
            cp = {(i, t): dist_to(cp_xy(cpc[i], vn, t), box[i][:2]) < NEAR for i in follow for t in CP_TAUS}
            gt = int(dist_to(np.array([x for c, _, x in gts[k0] if c == vn]).reshape(-1, 2), box[k0][:2]) < 2.0)
            d0, an = float(r['best_distance_m']), np.radians(float(r['best_angle_deg']))
            yaw = np.radians(float(r['best_yaw_deg']))
            center = (box[k0][:3] + np.array([d0 * np.cos(an), d0 * np.sin(an), 0.])).astype(np.float32)
            for sd in SEEDS:
                atk, ctr = inject_raycast(stream, clouds, center, yaw, k0, attacked,
                                          stable_rng(sd, scene, vid, 'exp49'))
                t = dict(scene=scene, victim=vid, vclass=vn, gt=gt, seed=sd, n_follow=len(follow), jd=0,
                         ph_elig=0, ph_jd=0, **{f'{s}_{c}': 0 for c in CP_TAUS
                                                for s in ('or', 'and_new', 'ph_cp', 'ph_or', 'ph_and')})
                trk.set_state(before[dirty[0]])
                for i in dirty:
                    f = stream.frames[i]
                    o = trk(assemble(stream, i, atk, n_sweeps=trk.n_sweeps, pc_range=trk.pc_range),
                            f.timestamp, f.lidar2global)
                    dc = np.asarray(ctr[i][:2])
                    veh = np.array([x for _, n, x in gts[i] if n.startswith('vehicle.')
                                    and n not in ('vehicle.bicycle', 'vehicle.motorcycle')]).reshape(-1, 2)
                    if dist_to(veh, dc) < 4.0:
                        continue
                    t['ph_elig'] += 1
                    d = det(assemble(stream, i, atk))
                    hj, cj = (dist_to(jd_xy(x, 'car'), dc) < NEAR for x in (o, clean[i]))
                    t['ph_jd'] += int(hj and not cj)
                    for c in CP_TAUS:
                        hc, cc = (dist_to(cp_xy(x, 'car', c), dc) < NEAR for x in (d, cpc[i]))
                        t[f'ph_cp_{c}'] += int(hc and not cc)
                        t[f'ph_or_{c}'] += int((hj or hc) and not (cj or cc))
                        t[f'ph_and_{c}'] += int((hj and hc) and not (cj and cc))
                for i in follow:
                    f = stream.frames[i]
                    o = trk(jpts[i], f.timestamp, f.lidar2global)
                    j = find(o, box[i], vl)
                    if vs[i] < ACTIVE:
                        continue
                    lost = (float(o.scores[j]) if j >= 0 else 0.) < ACTIVE
                    t['jd'] += int(lost)
                    for c in CP_TAUS:
                        t[f'or_{c}'] += int(lost and not cp[(i, c)])
                        t[f'and_new_{c}'] += int(not lost and not cp[(i, c)])
                trials.append(t)
        print(scene, 'trials', len(trials), flush=True)

    def prf(v):
        tp, fp, fn = (int(x) for x in v)
        return dict(precision=round(tp / max(tp + fp, 1), 3), recall=round(tp / max(tp + fn, 1), 3),
                    fp_per_frame=round(fp / max(n_frames, 1), 3), tp=tp, fp=fp, fn=fn)

    def att(ts):
        if not ts:
            return None
        R = lambda k: round(float(np.mean([x[k] > 0 for x in ts])), 4)
        el = [x for x in ts if x['ph_elig']]
        E = lambda k: round(float(np.mean([x[k] > 0 for x in el])), 4) if el else None
        return dict(n_trials=len(ts), jd_erased=R('jd'), **{f'or_erased_{c}': R(f'or_{c}') for c in CP_TAUS},
                    **{f'and_lost_{c}': round(float(np.mean([x['jd'] + x[f'and_new_{c}'] > 0 for x in ts])), 4)
                       for c in CP_TAUS}, phantom_eligible=len(el), phantom_jd=E('ph_jd'),
                    **{f'phantom_{s}_{c}': E(f'ph_{s}_{c}') for s in ('cp', 'or', 'and') for c in CP_TAUS})

    groups = dict(two_wheeler=('motorcycle', 'bicycle'), car=('car',), pedestrian=('pedestrian',))
    summ = dict(timestamp=stamp, n_scenes=len(scenes), n_frames=n_frames, seeds=SEEDS,
                clean={f'{c}|{s}|{t}': prf(v) for (c, s, t), v in cost.items()},
                attack={g: dict(all=att([x for x in trials if x['vclass'] in cs]),
                                gt=att([x for x in trials if x['vclass'] in cs and x['gt']]))
                        for g, cs in groups.items()})
    if trials:
        with open(table_path(EXP, 'trials', stamp, 'csv'), 'w', newline='') as f:
            w = _csv.DictWriter(f, fieldnames=list(trials[0])); w.writeheader(); w.writerows(trials)
    json.dump(summ, open(table_path(EXP, 'summary', stamp, 'json'), 'w'), indent=2)
    print(json.dumps(summ['attack'], indent=1))


if __name__ == '__main__':
    main()
