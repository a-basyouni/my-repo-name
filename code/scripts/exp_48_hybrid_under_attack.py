"""exp_48 -- The JDT3D + CenterPoint OR-for-VRU hybrid, actually run under attack.

Earlier work measured the hybrid only on clean data (exp_14) and carried its "no persistent
erasure" entry over from CenterPoint alone, on CenterPoint's own victims and without a score
cutoff (exp_07). Here the deployed OR rule is scored on JDT3D's victims at explicit CenterPoint
thresholds. Pool, placements and seeding are those of exp_23 (83 victims, 39 placements,
seed 0), so the JDT3D column must reproduce the exp_23 selection result.

Per clean follow frame a victim is
  JDT3D-reported   same-label track within 2 m scoring >= 0.4 (exp_23 rule)
  CP-reported(t)   CenterPoint two-wheeler within 2 m of the clean victim box, score >= t
  hybrid-erased    neither. A frame counts only if JDT3D's clean score was >= 0.4 (exp_23).
Two attackers: (a) fixed: the placement best against JDT3D alone (first maximum, as exp_23);
(b) adaptive: the placement, of 39, that erases the most hybrid frames. The clean control
(no attack) says how many of those frames CP misses with no attacker at all. On clean input
CenterPoint's output cannot depend on the placement, so it is computed once per frame.
The dirty window is also recorded, under the attacked input to both branches.

Run:  conda activate reclat && python scripts/exp_48_hybrid_under_attack.py
Output: results/tables/exp48_hybrid_under_attack/{trials,victims,summary}_<ts>.{csv,json}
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
from exp_23_oracle_audit import AFTER, K, build_placements, stable_rng  # noqa: E402
from reclat.data import SceneStream, assemble  # noqa: E402
from reclat.jdt3d import JDT3DTracker  # noqa: E402
from reclat.model import CLASSES, Detector  # noqa: E402
from reclat.paths import table_path, timestamp  # noqa: E402

EXP, RUN, AUDIT = 'exp48_hybrid_under_attack', '20261120_124924', '20261125_022215'
CP_TAUS = (0.2, 0.3, 0.4)
TWO, TWO_CAT, NEAR = {'motorcycle', 'bicycle'}, {'vehicle.motorcycle', 'vehicle.bicycle'}, 2.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--version', default='v1.0-trainval')
    ap.add_argument('--dataroot', default='/home/abdallah/data/nuscenes_trainval')
    ap.add_argument('--limit-scenes', type=int, default=0, help='smoke test only')
    args = ap.parse_args()
    from nuscenes.nuscenes import NuScenes
    pool = list(_csv.DictReader(open(table_path('exp06_jdt3d_optimized_attack', 'victims', RUN, 'csv'))))
    audit = {(r['scene'], r['victim']): r for r in
             _csv.DictReader(open(table_path('exp23_oracle_audit', 'victims', AUDIT, 'csv')))}
    by_scene = {}
    for r in pool:
        by_scene.setdefault(r['scene'], []).append(r)
    scenes = list(by_scene)[:args.limit_scenes or None]
    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    names = [s['name'] for s in nusc.scene]
    trk, det, P = JDT3DTracker(), Detector(), build_placements()
    stamp, trials, victims = timestamp(), [], []

    def near_cp(d, box):
        """Highest-scoring CenterPoint two-wheeler within NEAR of the box."""
        m = np.array([CLASSES[int(x)] in TWO for x in d.labels], bool)
        m &= np.linalg.norm(d.boxes[:, :2] - box[:2], axis=1) < NEAR
        return float(d.scores[m].max()) if m.any() else 0.0

    for scene in scenes:
        stream = SceneStream(nusc, names.index(scene))
        keys = [i for i, f in enumerate(stream.frames) if f.is_key_frame and i >= trk.n_sweeps]
        clouds = {j: stream.load(j) for j in range(len(stream))}
        jpts, cpdet = {}, {}

        def jstep(cl, i, clean):
            if clean and i not in jpts:
                jpts[i] = assemble(stream, i, clouds, n_sweeps=trk.n_sweeps, pc_range=trk.pc_range)
            pts = jpts[i] if clean else assemble(stream, i, cl, n_sweeps=trk.n_sweeps, pc_range=trk.pc_range)
            f = stream.frames[i]
            return trk(pts, f.timestamp, f.lidar2global)

        def cpclean(i):
            if i not in cpdet:
                cpdet[i] = det(assemble(stream, i, clouds))
            return cpdet[i]

        trk.reset()
        before, clean = {}, {}
        for i in keys:
            before[i] = trk.get_state()
            clean[i] = jstep(clouds, i, True)

        for r in by_scene[scene]:
            a, vid = int(r['attack_key']), r['victim']
            if a >= len(keys):
                continue
            k0 = keys[a]
            attacked = range(k0 - K, k0)
            dirty = [i for i in keys if any(j in attacked for j in range(i - trk.n_sweeps, i + 1))]
            follow = [i for i in keys if i > dirty[-1]][:AFTER]
            if not follow or any(vid not in clean[i].ids for i in [k0] + follow):
                continue
            win = [i for i in dirty + follow if vid in clean[i].ids]
            vl = int(clean[k0].labels[clean[k0].ids.index(vid)])
            vbox = {i: clean[i].boxes[clean[i].ids.index(vid)] for i in win}
            vsc = {i: float(clean[i].scores[clean[i].ids.index(vid)]) for i in win}
            cp = {i: near_cp(cpclean(i), vbox[i]) for i in win}

            # is the victim a real two-wheeler: GT within 2 m of its k0 box
            T = stream.frames[k0].lidar2global
            g = (T[:3, :3] @ vbox[k0][:3] + T[:3, 3])[:2]
            samp = nusc.get('sample', nusc.get('sample_data', stream.frames[k0].token)['sample_token'])
            anns = [nusc.get('sample_annotation', t) for t in samp['anns']]
            gt = int(any(x['category_name'] in TWO_CAT and
                         np.linalg.norm(np.array(x['translation'][:2]) - g) < 2.0 for x in anns))

            mine = []
            for p, (dist, ang, yaw) in enumerate(P):
                center = (vbox[k0][:3] + np.array([dist * np.cos(ang), dist * np.sin(ang), 0.])).astype(np.float32)
                atk, _ = inject_raycast(stream, clouds, center, yaw, k0, attacked,
                                        stable_rng(0, scene, vid, p))
                trk.set_state(before[dirty[0]])
                t = dict(scene=scene, victim=vid, vclass=r['victim_class'], gt=gt, pidx=p,
                         n_follow=len(follow), **{f'dirty_hyb_{c}': 0 for c in CP_TAUS},
                         jd=0, **{f'hyb_{c}': 0 for c in CP_TAUS}, dirty_jd=0)
                for i in dirty:
                    o = jstep(atk, i, False)
                    if i not in vbox or vsc[i] < ACTIVE:
                        continue
                    j = find(o, vbox[i], vl)
                    if (float(o.scores[j]) if j >= 0 else 0.) < ACTIVE:
                        t['dirty_jd'] += 1
                        s = near_cp(det(assemble(stream, i, atk)), vbox[i])
                        for c in CP_TAUS:
                            t[f'dirty_hyb_{c}'] += int(s < c)
                for i in follow:
                    o = jstep(clouds, i, True)
                    j = find(o, vbox[i], vl)
                    if (float(o.scores[j]) if j >= 0 else 0.) < ACTIVE <= vsc[i]:
                        t['jd'] += 1
                        for c in CP_TAUS:
                            t[f'hyb_{c}'] += int(cp[i] < c)
                mine.append(t)
            trials += mine
            b = max(range(len(mine)), key=lambda q: mine[q]['jd'])      # first maximum, as exp_23
            v = dict(scene=scene, victim=vid, vclass=r['victim_class'], gt=gt,
                     clean_score=r['victim_clean_mean_score'], n_follow=len(follow), best_pidx=b,
                     audit_frames=int(audit[(scene, vid)]['sel_frames']), jd_fixed=mine[b]['jd'])
            for c in CP_TAUS:
                v[f'cp_clean_miss_{c}'] = sum(cp[i] < c for i in follow)
                v[f'hyb_fixed_{c}'] = mine[b][f'hyb_{c}']
                v[f'hyb_adaptive_{c}'] = max(m[f'hyb_{c}'] for m in mine)
                v[f'dirty_hyb_adaptive_{c}'] = max(m[f'dirty_hyb_{c}'] for m in mine)
            v['dirty_jd_adaptive'] = max(m['dirty_jd'] for m in mine)
            victims.append(v)
            print(scene, vid, 'gt', gt, 'jd', v['jd_fixed'], '(audit', v['audit_frames'], ')',
                  [(c, v[f'hyb_fixed_{c}'], v[f'hyb_adaptive_{c}']) for c in CP_TAUS], flush=True)

    def agg(vs):
        e = [v for v in vs if v['jd_fixed'] > 0]
        d = dict(n=len(vs), jdt3d_erased=len(e), jdt3d_frames=sum(v['jd_fixed'] for v in vs))
        for c in CP_TAUS:
            d[f'cp_{c}'] = dict(
                fixed_erased=sum(v[f'hyb_fixed_{c}'] > 0 for v in vs), fixed_frames=sum(v[f'hyb_fixed_{c}'] for v in vs),
                adaptive_erased=sum(v[f'hyb_adaptive_{c}'] > 0 for v in vs),
                adaptive_frames=sum(v[f'hyb_adaptive_{c}'] for v in vs),
                cp_clean_miss_any=sum(v[f'cp_clean_miss_{c}'] > 0 for v in vs),
                dirty_hybrid_lost=sum(v[f'dirty_hyb_adaptive_{c}'] > 0 for v in vs))
        d['dirty_jdt3d_lost'] = sum(v['dirty_jd_adaptive'] > 0 for v in vs)
        return d

    summ = dict(timestamp=stamp, cp_taus=CP_TAUS, placements=len(P),
                audit_mismatch=[(v['scene'], v['victim'], v['jd_fixed'], v['audit_frames'])
                                for v in victims if v['jd_fixed'] != v['audit_frames']],
                all=agg(victims), gt_supported=agg([v for v in victims if v['gt']]))
    for nm, rows in (('victims', victims), ('trials', trials)):
        with open(table_path(EXP, nm, stamp, 'csv'), 'w', newline='') as f:
            w = _csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump(summ, open(table_path(EXP, 'summary', stamp, 'json'), 'w'), indent=2)
    print(json.dumps(summ, indent=2))


if __name__ == '__main__':
    main()
