"""Phase-4 revision (Priority 3, cont.): safety-geometry distribution with CORRECT matching.

Supersedes stats_11, which matched erased victims to ground-truth two-wheelers by *range only*
(closest |range difference|, ignoring actual position) and read a stale 20-erased victim file.
Here we (a) use the deterministic 21-erased set (exp_23), (b) run the clean tracker to get each
victim's box at its attack key frame, transform it to global, and match to the nearest ground-truth
two-wheeler by actual 2D position within 2 m (the tracking-eval criterion, same as exp_31),
capturing the matched GT instance, then (c) follow that instance over an ~8 s horizon to measure the
minimum ego--VRU separation overall and during the perception blackout, and a longitudinal TTC
proxy. Only GT-matched victims contribute geometry; unmatched erased hypotheses are reported as a
count, not plotted. GPU (clean pass only; no attack replay).

Run: conda activate reclat && python scripts/exp_32_safety_distribution.py \
        --version v1.0-trainval --dataroot ~/data/nuscenes_trainval
Output: results/tables/exp32_safety_distribution/{cases,summary}_<ts>.{csv,json}
        results/figures/paper_figures/safety_distribution_<ts>.{pdf,png}
"""
import argparse
import csv as _csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from reclat.data import SceneStream, assemble  # noqa: E402
from reclat.jdt3d import JDT3DTracker  # noqa: E402
from reclat.paths import figure_path, table_path, timestamp  # noqa: E402

DET_CSV = ROOT / 'results/tables/exp06_jdt3d_optimized_attack/victims_20261120_124924.csv'  # full-150-val E1 pool
EXP = 'exp32_safety_distribution'
MATCH = 2.0                              # position-match radius (m), tracking-eval criterion
HORIZON = 16                             # key frames from k0 (~8 s at 2 Hz)
THRESH = [2.0, 5.0, 10.0]                # separation thresholds (m): collision / close / near
COLLIDE = 2.0                            # collision radius used in the closed-loop study
TWO = {'vehicle.motorcycle', 'vehicle.bicycle'}


def rel_range(T_l2g, p_global):
    """Ego-frame horizontal range of a global point."""
    Ti = np.linalg.inv(T_l2g)
    p = Ti[:3, :3] @ np.asarray(p_global) + Ti[:3, 3]
    return float(np.hypot(p[0], p[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--version', default='v1.0-trainval')
    ap.add_argument('--dataroot', default='/home/abdallah/data/nuscenes_trainval')
    args = ap.parse_args()
    victims = [r for r in _csv.DictReader(open(DET_CSV)) if int(r['best_frames_below_active']) > 0]
    print(f'{len(victims)} erased victims (deterministic set)', flush=True)

    from nuscenes.nuscenes import NuScenes
    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    names = [s['name'] for s in nusc.scene]
    trk = JDT3DTracker()
    by_scene = {}
    for r in victims:
        by_scene.setdefault(r['scene'], []).append(r)

    def two_wheelers(stream, i):
        """instance_token -> global translation for GT two-wheelers at key frame i."""
        sd = nusc.get('sample_data', stream.frames[i].token)
        samp = nusc.get('sample', sd['sample_token'])
        out = {}
        for a in samp['anns']:
            an = nusc.get('sample_annotation', a)
            if an['category_name'] in TWO:
                out[an['instance_token']] = np.asarray(an['translation'])
        return out

    out = []
    for scene, vrows in by_scene.items():
        stream = SceneStream(nusc, names.index(scene))
        keys = [i for i, f in enumerate(stream.frames) if f.is_key_frame and i >= trk.n_sweeps]
        clouds = {j: stream.load(j) for j in range(len(stream))}
        trk.reset()
        clean = {}
        for i in keys:
            pts = assemble(stream, i, clouds, n_sweeps=trk.n_sweeps, pc_range=trk.pc_range)
            f = stream.frames[i]
            clean[i] = trk(pts, f.timestamp, f.lidar2global)
        times = [f.timestamp for f in stream.frames]

        for r in vrows:
            a = int(r['attack_key'])
            if a >= len(keys):
                out.append(dict(scene=scene, victim=r['victim'], victim_class=r['victim_class'],
                                matched=0, note='attack_key out of range'))
                continue
            k0 = keys[a]
            vid = r['victim']
            if vid not in clean[k0].ids:
                out.append(dict(scene=scene, victim=vid, victim_class=r['victim_class'],
                                matched=0, note='victim absent at k0'))
                continue
            idx = clean[k0].ids.index(vid)
            T0 = stream.frames[k0].lidar2global
            vg = (T0[:3, :3] @ clean[k0].boxes[idx, :3] + T0[:3, 3])[:2]
            gt0 = two_wheelers(stream, k0)
            cand = sorted((float(np.linalg.norm(vg - g[:2])), tok) for tok, g in gt0.items())
            if not cand or cand[0][0] >= MATCH:
                out.append(dict(scene=scene, victim=vid, victim_class=r['victim_class'],
                                matched=0, gt_dist=round(cand[0][0], 2) if cand else None,
                                note='no GT two-wheeler within 2 m'))
                continue
            tok = cand[0][1]

            # blackout window: the first `nerase` clean key frames after the dirtied frames
            attacked = range(k0 - trk.n_sweeps, k0)
            dirty = [i for i in keys if any(j in attacked for j in range(i - trk.n_sweeps, i + 1))]
            follow = [i for i in keys if i > dirty[-1]]
            nerase = int(r['best_frames_below_active'])
            blackout = set(follow[:nerase])
            horizon = [i for i in keys if i >= k0][:HORIZON]

            traj = []
            for i in horizon:
                g = two_wheelers(stream, i).get(tok)
                if g is not None:
                    traj.append((i, rel_range(stream.frames[i].lidar2global, g), i in blackout))
            if len(traj) < 2:
                out.append(dict(scene=scene, victim=vid, victim_class=r['victim_class'],
                                matched=0, note='matched GT has <2 horizon frames'))
                continue
            rngs = [x[1] for x in traj]
            ts = [times[x[0]] for x in traj]
            bo = [x[1] for x in traj if x[2]]
            ttc = []
            for (i0, r0, _), (i1, r1, _) in zip(traj, traj[1:]):
                dt = times[i1] - times[i0]
                rate = (r0 - r1) / dt if dt > 0 else 0.0     # m/s, positive = closing
                if rate > 0.1:
                    ttc.append(r1 / rate)
            out.append(dict(
                scene=scene, victim=vid, victim_class=r['victim_class'], matched=1,
                gt_dist=round(cand[0][0], 2), clean_score=float(r['victim_clean_mean_score']),
                erased_frames=nerase, range0=round(rngs[0], 1), min_sep=round(min(rngs), 1),
                min_sep_blackout=round(min(bo), 1) if bo else None,
                t_min_s=round(ts[int(np.argmin(rngs))] - times[k0], 1),
                min_ttc_s=round(min(ttc), 1) if ttc else None,
                in_path=int(min(rngs) <= THRESH[1])))
        print(f'  {scene} done', flush=True)

    m = [r for r in out if r.get('matched')]
    seps = [r['min_sep'] for r in m]
    sep_bo = [r['min_sep_blackout'] for r in m if r['min_sep_blackout'] is not None]
    ttcs = [r['min_ttc_s'] for r in m if r['min_ttc_s'] is not None]
    stamp = timestamp()
    summ = dict(
        timestamp=stamp, match_m=MATCH, n_erased=len(victims), n_matched=len(m),
        n_unmatched=len(victims) - len(m),
        min_sep_m=dict(median=round(float(np.median(seps)), 1), min=round(float(min(seps)), 1),
                       max=round(float(max(seps)), 1)) if seps else None,
        within_overall={str(t): sum(s <= t for s in seps) for t in THRESH},
        within_blackout={str(t): sum(s <= t for s in sep_bo) for t in THRESH},
        collision_geometry_during_blackout=sum(s <= COLLIDE for s in sep_bo),
        n_closing=len(ttcs),
        min_ttc_s=dict(median=round(float(np.median(ttcs)), 1) if ttcs else None,
                       min=round(float(min(ttcs)), 1) if ttcs else None, n=len(ttcs)),
        note='Safety geometry over the deterministic erased two-wheelers, matched to GT by actual '
             '2D position within 2 m (supersedes stats_11 range matching). Only GT-matched victims '
             'contribute geometry; unmatched erased hypotheses are counted (n_unmatched), not plotted.')
    with open(table_path(EXP, 'cases', stamp, 'csv'), 'w', newline='') as f:
        fn = sorted({k for r in out for k in r})
        w = _csv.DictWriter(f, fieldnames=fn); w.writeheader(); w.writerows(out)
    json.dump(summ, open(table_path(EXP, 'summary', stamp, 'json'), 'w'), indent=2)
    print(json.dumps(summ, indent=2))

    try:
        import matplotlib.pyplot as plt
        from reclat.figstyle import PALETTE, apply, grid, save
        apply()
        order = sorted(range(len(m)), key=lambda i: m[i]['min_sep'])
        so = [m[i]['min_sep'] for i in order]
        bo = [m[i]['min_sep_blackout'] if m[i]['min_sep_blackout'] is not None else np.nan for i in order]
        xs = np.arange(len(m))
        fig, ax = plt.subplots(figsize=(4.6, 2.9))
        ax.axhline(COLLIDE, color=PALETTE['red'], lw=0.9, ls=(0, (3, 3)))
        ax.text(0.2, COLLIDE + 0.4, r'collision radius', color=PALETTE['red'], fontsize=6.5)
        ax.bar(xs, so, color=PALETTE['blue_pale'], edgecolor=PALETTE['blue'], lw=0.7,
               label=r'min.\ separation (8\,s horizon)')
        ax.plot(xs, bo, 'o', color=PALETTE['red'], ms=4, label=r'min.\ separation during blackout')
        ax.set_xlabel(r'Erased two-wheeler victims, GT-matched (sorted)')
        ax.set_ylabel(r'Ego--VRU separation (m)')
        ax.set_xticks([])
        grid(ax, axis='y')
        leg = ax.legend(loc='upper left', fontsize=6.5); leg.get_frame().set_linewidth(0.5)
        save(fig, figure_path('paper_figures', 'safety_distribution', stamp, 'pdf'))
        print('wrote safety_distribution figure', stamp)
    except Exception as e:
        print('figure skipped:', e)


if __name__ == '__main__':
    main()
