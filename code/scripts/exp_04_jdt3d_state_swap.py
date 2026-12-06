"""Experiment 4: which part of JDT3D's state carries the residual of experiment 3?

After the attack, just before the first key frame with a fully clean point
queue, the carried track queries are edited. Four arms, same clean input from
then on:

  attacked        nothing changed (this is experiment 3)
  minus_phantom   the phantom's own query is deleted; real objects keep their
                  attacked-run queries
  plus_phantom    the clean run's queries, with the phantom's query added
  clean_swap      all queries replaced by the clean run's (must give exactly
                  the clean output: it checks that the queries are the whole state)

Run:  conda activate reclat && python scripts/exp_04_jdt3d_state_swap.py [--scenes all]
Output: results/tables/exp04_jdt3d_state_swap/{frames,summary}_<timestamp>.{csv,json}
"""
import argparse
import copy
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from nuscenes.nuscenes import NuScenes

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from exp_03_jdt3d_recovery import NEAR, differing, matched_change  # noqa: E402
from reclat.attack import harvest_car, inject, place_in_free_space  # noqa: E402
from reclat.data import SceneStream, assemble  # noqa: E402
from reclat.jdt3d import JDT3DTracker  # noqa: E402
from reclat.paths import table_path, timestamp  # noqa: E402

DATAROOT = '/home/abdallah/data/nuscenes'
EXP = 'exp04_jdt3d_state_swap'
ARMS = ['attacked', 'minus_phantom', 'plus_phantom', 'clean_swap']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenes', nargs='+', default=['scene-0103'], help="scene names, or 'all'")
    ap.add_argument('--donor', default='scene-0061')
    ap.add_argument('--K', type=int, nargs='+', default=[1])
    ap.add_argument('--attack-keys', type=int, nargs='+', default=[8, 16, 24])
    ap.add_argument('--after', type=int, default=20, help='clean key frames to follow')
    args = ap.parse_args()

    nusc = NuScenes('v1.0-mini', DATAROOT, verbose=False)
    names = [s['name'] for s in nusc.scene]
    scenes = names if args.scenes == ['all'] else args.scenes
    trk = JDT3DTracker()
    Instances = type(trk.model.generate_empty_instance())
    car = harvest_car(nusc, names.index(args.donor))
    stamp, rows, summary = timestamp(), [], []

    def step(stream, clouds, i):
        f = stream.frames[i]
        return trk(assemble(stream, i, clouds, n_sweeps=trk.n_sweeps, pc_range=trk.pc_range),
                   f.timestamp, f.lidar2global)

    for scene in scenes:
        stream = SceneStream(nusc, names.index(scene))
        keys = [i for i, f in enumerate(stream.frames) if f.is_key_frame and i >= trk.n_sweeps]
        clouds = {j: stream.load(j) for j in range(len(stream))}
        times = [f.timestamp for f in stream.frames]
        trk.reset()
        clean, before = {}, {}
        for i in keys:
            before[i] = trk.get_state()
            clean[i] = step(stream, clouds, i)

        for a in args.attack_keys:
            if a >= len(keys) - 2:
                continue
            k0 = keys[a]
            try:
                phantom = place_in_free_space(car, clouds[k0], clean[k0].boxes[:, :2])
            except RuntimeError:
                continue
            for K in args.K:
                attacked = range(k0 - K, k0)
                atk_clouds, centers = inject(stream, clouds, phantom, k0, attacked)
                dirty = [i for i in keys if any(j in attacked for j in range(i - trk.n_sweeps, i + 1))]
                f1 = next(i for i in keys if i > dirty[-1])           # first fully clean key frame
                follow = [i for i in keys if i >= f1][:args.after]

                # attacked frames: collect the phantom's track ids, end with the state before f1
                trk.set_state(before[dirty[0]])
                ph_ids = set()
                for i in dirty:
                    out = step(stream, atk_clouds, i)
                    c = clean[i]
                    d = np.linalg.norm(out.boxes[:, :2] - centers[i][:2], axis=1)
                    dc = np.linalg.norm(c.boxes[:, :2] - centers[i][:2], axis=1) if len(c.scores) else np.array([9e9])
                    if not (dc < NEAR).any():
                        ph_ids |= {int(out.ids[k].split('-')[1]) for k in np.where(d < NEAR)[0]}
                s_atk, s_cln = trk.get_state(), before[f1]
                ti_a, ti_c = s_atk['track_instances'], s_cln['track_instances']
                is_ph = torch.tensor([int(x) in ph_ids for x in ti_a.obj_idxes.tolist()],
                                     dtype=torch.bool, device=ti_a.obj_idxes.device)
                n_ph = int(is_ph.sum())

                states = {'attacked': s_atk, 'clean_swap': s_cln}
                s = copy.deepcopy(s_atk)
                s['track_instances'] = ti_a[~is_ph]
                states['minus_phantom'] = s
                s = copy.deepcopy(s_cln)
                s['track_instances'] = Instances.cat([ti_c, ti_a[is_ph]]) if n_ph else ti_c
                states['plus_phantom'] = s

                for arm in ARMS:
                    trk.set_state(states[arm])
                    max_div, last_div, flips = 0.0, 0.0, 0
                    for n, i in enumerate(follow):
                        out, c = step(stream, clouds, i), clean[i]
                        extra, missing = differing(out, c)
                        dscore, dshift = matched_change(out, c)
                        t = times[i] - times[k0]
                        max_div = max(max_div, dscore)
                        if dscore > 1e-3 or extra or missing:
                            last_div = t
                        flips += int(bool(extra or missing))
                        rows.append(dict(scene=scene, attack_key=a, K=K, arm=arm, step=n + 1, frame=i,
                                         t_after_attack_s=round(t, 3), extra=extra, missing=missing,
                                         max_score_change=round(dscore, 5), max_center_shift_m=round(dshift, 4),
                                         queries_carried=len(trk.memory())))
                    summary.append(dict(scene=scene, attack_key=a, K=K, arm=arm, phantom_queries=n_ph,
                                        queries_attacked=len(ti_a), queries_clean=len(ti_c),
                                        max_score_change=round(max_div, 4), output_differs_s=round(last_div, 2),
                                        frames_with_track_flip=flips,
                                        followed_s=round(times[follow[-1]] - times[k0], 2)))
                    print(f'{scene} key {a:2d} K={K:2d} {arm:13s} phantom queries {n_ph} | max score change '
                          f'{max_div:.4f} | differs until {last_div:.2f} s | flip frames {flips}', flush=True)

    frames_csv = table_path(EXP, 'frames', stamp, 'csv')
    with open(frames_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    json.dump(dict(timestamp=stamp, scenes=scenes, arms=ARMS, runs=summary),
              open(table_path(EXP, 'summary', stamp, 'json'), 'w'), indent=2)
    print(f'wrote {frames_csv.parent}/{{frames,summary}}_{stamp}')


if __name__ == '__main__':
    main()
