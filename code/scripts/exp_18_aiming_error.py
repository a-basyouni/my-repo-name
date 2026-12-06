"""Aiming-error robustness (Paper 1 realizability strengthener).

A real spoofer cannot place the decoy exactly where the attack wants it. This asks
how much the erasure survives aiming error: for each victim that the attack erases
at its best placement, we offset the decoy centre by a growing radius in several
ground-plane directions and re-run the attack, then report the erasure rate as a
function of the offset. A high tolerance means the attack does not need precise aim.

Reuses the exp_06 attack (inject_raycast, find). GPU.

Run:  conda activate reclat && python scripts/exp_18_aiming_error.py \
          --version v1.0-trainval --dataroot ~/data/nuscenes_trainval
Output: results/tables/exp18_aiming_error/{summary,curve}_<ts>.{json,csv}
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
from reclat.data import SceneStream, assemble  # noqa: E402
from reclat.jdt3d import JDT3DTracker  # noqa: E402
from reclat.paths import table_path, timestamp  # noqa: E402

EXP6, RUN = 'exp06_jdt3d_optimized_attack', '20261120_124924'  # full-150-val E1 pool (83 victims)
K, AFTER = 10, 6
OFFSETS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5]        # m, decoy aiming error radius
DIRS = 6                                           # ground-plane directions per radius


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--version', default='v1.0-trainval')
    ap.add_argument('--dataroot', default='/home/abdallah/data/nuscenes_trainval')
    ap.add_argument('--victims-csv', default=None, help='override victims CSV (e.g. the deterministic exp06fmt set)')
    args = ap.parse_args()
    vpath = args.victims_csv or table_path(EXP6, 'victims', RUN, 'csv')
    rows = list(_csv.DictReader(open(vpath)))
    erased = [r for r in rows if int(r['best_frames_below_active']) > 0]
    print(f'{len(erased)} erased victims (best placement) to test for aiming tolerance')

    from nuscenes.nuscenes import NuScenes
    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    names = [s['name'] for s in nusc.scene]
    trk = JDT3DTracker()
    rng = np.random.default_rng(0)

    by_scene = {}
    for r in erased:
        by_scene.setdefault(r['scene'], []).append(r)

    # offset -> list of per-(victim,direction) erased flags
    hits = {o: [] for o in OFFSETS}
    per_victim = []

    for scene, vrows in by_scene.items():
        stream = SceneStream(nusc, names.index(scene))
        keys = [i for i, f in enumerate(stream.frames) if f.is_key_frame and i >= trk.n_sweeps]
        clouds = {j: stream.load(j) for j in range(len(stream))}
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
        before, clean = {}, {}
        for i in keys:
            before[i] = trk.get_state()
            clean[i] = step(clouds, i, True)

        for r in vrows:
            a = int(r['attack_key'])
            if a >= len(keys):
                continue
            k0 = keys[a]
            attacked = range(k0 - K, k0)
            dirty = [i for i in keys if any(j in attacked for j in range(i - trk.n_sweeps, i + 1))]
            follow = [i for i in keys if i > dirty[-1]][:AFTER]
            window = dirty + follow
            vid = r['victim']
            if vid not in clean[k0].ids:
                continue
            vlabel = int(clean[k0].labels[clean[k0].ids.index(vid)])
            vbox = {i: clean[i].boxes[clean[i].ids.index(vid)] for i in window}
            vscore = {i: float(clean[i].scores[clean[i].ids.index(vid)]) for i in window}
            best_d = float(r['best_distance_m']); best_ang = np.radians(float(r['best_angle_deg']))
            yaw = np.radians(float(r['best_yaw_deg']))
            base = vbox[k0][:3] + np.array([best_d * np.cos(best_ang), best_d * np.sin(best_ang), 0.0])

            def run(center):
                atk, _ = inject_raycast(stream, clouds, center.astype(np.float32), yaw, k0, attacked, rng)
                trk.set_state(before[dirty[0]])
                for i in dirty:
                    step(atk, i, False)
                below = 0
                for i in follow:
                    out = step(clouds, i, True)
                    j = find(out, vbox[i], vlabel)
                    s = float(out.scores[j]) if j >= 0 else 0.0
                    below += int(s < ACTIVE <= vscore[i])
                return below > 0

            vrow = dict(scene=scene, victim=vid, vclass=r['victim_class'])
            for o in OFFSETS:
                if o == 0.0:
                    flags = [run(base)]
                else:
                    flags = []
                    for d in range(DIRS):
                        th = 2 * np.pi * d / DIRS
                        off = np.array([o * np.cos(th), o * np.sin(th), 0.0])
                        flags.append(run(base + off))
                rate = float(np.mean(flags))
                hits[o].extend(flags)
                vrow[f'off_{o}'] = round(rate, 2)
            per_victim.append(vrow)
            print(f"  {scene} {r['victim_class']:10s} "
                  + " ".join(f"{o}m:{vrow[f'off_{o}']:.2f}" for o in OFFSETS), flush=True)

    curve = {str(o): dict(erasure_rate=round(float(np.mean(hits[o])), 3), n=len(hits[o])) for o in OFFSETS}
    # tolerance: largest offset whose erasure rate is >= half the zero-offset rate
    base_rate = curve[str(0.0)]['erasure_rate']
    tol = max([o for o in OFFSETS if curve[str(o)]['erasure_rate'] >= 0.5 * base_rate], default=0.0)
    stamp = timestamp()
    summary = dict(timestamp=stamp, run=RUN, n_victims=len(per_victim), offsets_m=OFFSETS, dirs=DIRS,
                   erasure_rate_by_offset=curve, half_life_offset_m=tol,
                   note='Erasure rate vs decoy aiming-error radius. The attack tolerates up to '
                        'half_life_offset_m of placement error before the erasure rate falls below '
                        'half its no-error value.')
    json.dump(summary, open(table_path('exp18_aiming_error', 'summary', stamp, 'json'), 'w'), indent=2)
    if per_victim:
        with open(table_path('exp18_aiming_error', 'curve', stamp, 'csv'), 'w', newline='') as f:
            fn = ['scene', 'victim', 'vclass'] + [f'off_{o}' for o in OFFSETS]
            w = _csv.DictWriter(f, fieldnames=fn); w.writeheader(); w.writerows(per_victim)
    print(json.dumps(summary, indent=2))
    print(f"wrote {table_path('exp18_aiming_error', 'summary', stamp, 'json')}")


if __name__ == '__main__':
    main()
