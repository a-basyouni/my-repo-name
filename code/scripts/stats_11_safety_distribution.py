"""Safety-geometry distribution over the erased two-wheelers (Paper 1, honest safety breadth).

The closed-loop study (exp_11) is one worked collision (scene-1064). Reviewers asked
for more than one scenario. Manufacturing extra collisions would be contrived
(stats_05/06 already showed in-path erased VRUs are rare), so instead we characterise
the *distribution* of safety-relevant geometry across all erased two-wheelers: for each,
the minimum ego--VRU separation over an ~8 s horizon, the minimum separation during the
perception blackout (the erasure window, when the ego is blind to that road user), and a
longitudinal time-to-collision (TTC) proxy from the closing rate. This bounds the
population-level risk honestly: most erased VRUs stay far from the ego, a tail comes
close, and scene-1064 is the worked case in the tail.

GPU-free: nuScenes ground truth + ego poses only. Reuses stats_06's geometry.

Run:  conda activate reclat && python scripts/stats_11_safety_distribution.py \
          --version v1.0-trainval --dataroot ~/data/nuscenes_trainval
Output: results/tables/stats11_safety_distribution/{cases,summary}_<ts>.{csv,json}
        results/figures/paper_figures/safety_distribution_<ts>.{pdf,png}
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
from reclat.data import SceneStream  # noqa: E402
from reclat.paths import figure_path, table_path, timestamp  # noqa: E402

EXP = 'stats11_safety_distribution'
TWO = {'vehicle.motorcycle': 'motorcycle', 'vehicle.bicycle': 'bicycle'}
N_SWEEPS, ATTACK_KEY, AFTER = 10, 16, 6
HORIZON = 16                       # key frames from k0 (~8 s at 2 Hz)
THRESH = [2.0, 5.0, 10.0]          # separation thresholds (m): collision / close / near
COLLIDE = 2.0                      # collision radius used in the closed-loop study


def rel(T_l2g, p_global):
    Ti = np.linalg.inv(T_l2g)
    p = Ti[:3, :3] @ np.asarray(p_global) + Ti[:3, 3]
    return float(np.hypot(p[0], p[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--version', default='v1.0-trainval')
    ap.add_argument('--dataroot', default='/home/abdallah/data/nuscenes_trainval')
    ap.add_argument('--victims', default=str(ROOT / 'results/tables/exp06_jdt3d_optimized_attack'
                                             / 'victims_20261016_173651.csv'))
    args = ap.parse_args()
    erased = [r for r in csv.DictReader(open(args.victims)) if int(r['best_frames_below_active']) > 0]
    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    names = [s['name'] for s in nusc.scene]
    stamp, out = timestamp(), []

    by_scene = {}
    for r in erased:
        by_scene.setdefault(r['scene'], []).append(r)

    for scene, vics in by_scene.items():
        stream = SceneStream(nusc, names.index(scene))
        keys = [i for i, f in enumerate(stream.frames) if f.is_key_frame and i >= N_SWEEPS]
        if ATTACK_KEY + 2 + AFTER >= len(keys):
            for r in vics:
                out.append(dict(scene=scene, victim=r['victim'], victim_class=r['victim_class'], matched=0))
            continue
        k0 = keys[ATTACK_KEY]
        attacked = range(k0 - N_SWEEPS, k0)
        dirty = [i for i in keys if any(j in attacked for j in range(i - N_SWEEPS, i + 1))]
        follow = [i for i in keys if i > dirty[-1]][:AFTER]
        horizon = [i for i in keys if i >= k0][:HORIZON]
        times = [f.timestamp for f in stream.frames]

        def tw(i):
            sd = nusc.get('sample_data', stream.frames[i].token)
            samp = nusc.get('sample', sd['sample_token'])
            T = stream.frames[i].lidar2global
            return {nusc.get('sample_annotation', a)['instance_token']:
                    rel(T, nusc.get('sample_annotation', a)['translation'])
                    for a in samp['anns']
                    if nusc.get('sample_annotation', a)['category_name'] in TWO}

        gt0 = tw(k0)
        for r in vics:
            vr = float(r['victim_range_m'])
            cand = sorted((abs(rng - vr), tok) for tok, rng in gt0.items())
            if not cand:
                out.append(dict(scene=scene, victim=r['victim'], victim_class=r['victim_class'], matched=0))
                continue
            tok = cand[0][1]
            nerase = int(r['best_frames_below_active'])
            blackout = set(follow[:nerase])
            traj = [(i, tw(i)[tok], i in blackout) for i in horizon if tok in tw(i)]
            if len(traj) < 2:
                out.append(dict(scene=scene, victim=r['victim'], victim_class=r['victim_class'], matched=0))
                continue
            rngs = [x[1] for x in traj]
            ts = [times[x[0]] for x in traj]
            bo = [x[1] for x in traj if x[2]]
            # longitudinal TTC proxy: range / closing rate, over consecutive frames where closing
            ttc = []
            for (i0, r0, _), (i1, r1, _) in zip(traj, traj[1:]):
                dt = times[i1] - times[i0]
                rate = (r0 - r1) / dt if dt > 0 else 0.0     # m/s, positive = closing
                if rate > 0.1:
                    ttc.append(r1 / rate)
            out.append(dict(
                scene=scene, victim=r['victim'], victim_class=r['victim_class'], matched=1,
                clean_score=float(r['victim_clean_mean_score']), erased_frames=nerase,
                range0=round(rngs[0], 1), min_sep=round(min(rngs), 1),
                min_sep_blackout=round(min(bo), 1) if bo else None,
                t_min_s=round(ts[int(np.argmin(rngs))] - times[k0], 1),
                min_ttc_s=round(min(ttc), 1) if ttc else None,
                in_path=int(min(rngs) <= THRESH[1])))

    m = [r for r in out if r.get('matched')]
    seps = [r['min_sep'] for r in m]
    sep_bo = [r['min_sep_blackout'] for r in m if r['min_sep_blackout'] is not None]
    ttcs = [r['min_ttc_s'] for r in m if r['min_ttc_s'] is not None]
    summ = dict(
        timestamp=stamp, n_erased=len(erased), n_matched=len(m),
        min_sep_m=dict(median=round(float(np.median(seps)), 1), min=round(float(min(seps)), 1),
                       max=round(float(max(seps)), 1)),
        within_overall={str(t): sum(s <= t for s in seps) for t in THRESH},
        within_blackout={str(t): sum(s <= t for s in sep_bo) for t in THRESH},
        collision_geometry_during_blackout=sum(s <= COLLIDE for s in sep_bo),
        min_ttc_s=dict(median=round(float(np.median(ttcs)), 1) if ttcs else None,
                       min=round(float(min(ttcs)), 1) if ttcs else None, n=len(ttcs)),
        note='Distribution of safety-relevant geometry over the erased two-wheelers. '
             '"within_blackout" counts victims whose minimum ego separation during the erasure '
             'window falls under each threshold; these are the operationally dangerous cases. '
             'Most erased VRUs stay far from the ego; scene-1064 is the worked collision case.')
    with open(table_path(EXP, 'cases', stamp, 'csv'), 'w', newline='') as f:
        fn = sorted({k for r in out for k in r})
        w = csv.DictWriter(f, fieldnames=fn); w.writeheader(); w.writerows(out)
    json.dump(summ, open(table_path(EXP, 'summary', stamp, 'json'), 'w'), indent=2)
    print(json.dumps(summ, indent=2))

    # figure: min ego separation over the horizon vs during the blackout, per victim
    try:
        sys.path.insert(0, str(ROOT / 'src'))
        import matplotlib.pyplot as plt
        from reclat.figstyle import PALETTE, apply, grid, save
        apply()
        xs = np.arange(len(m))
        order = sorted(range(len(m)), key=lambda i: m[i]['min_sep'])
        so = [m[i]['min_sep'] for i in order]
        bo = [m[i]['min_sep_blackout'] if m[i]['min_sep_blackout'] is not None else np.nan for i in order]
        fig, ax = plt.subplots(figsize=(4.6, 2.9))
        ax.axhline(COLLIDE, color=PALETTE['red'], lw=0.9, ls=(0, (3, 3)))
        ax.text(0.2, COLLIDE + 0.4, r'collision radius', color=PALETTE['red'], fontsize=6.5)
        ax.bar(xs, so, color=PALETTE['blue_pale'], edgecolor=PALETTE['blue'], lw=0.7,
               label=r'min.\ separation (8\,s horizon)')
        ax.plot(xs, bo, 'o', color=PALETTE['red'], ms=4, label=r'min.\ separation during blackout')
        ax.set_xlabel(r'Erased two-wheeler victims (sorted)')
        ax.set_ylabel(r'Ego--VRU separation (m)')
        ax.set_xticks([])
        grid(ax, axis='y')
        leg = ax.legend(loc='upper left', fontsize=6.5); leg.get_frame().set_linewidth(0.5)
        save(fig, figure_path('paper_figures', 'safety_distribution', stamp, 'pdf'))
        print('wrote safety_distribution figure')
    except Exception as e:
        print('figure skipped:', e)
    print(f"wrote {table_path(EXP, 'summary', stamp, 'json').parent}/*_{stamp}")


if __name__ == '__main__':
    main()
