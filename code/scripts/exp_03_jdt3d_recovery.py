"""Experiment 3: recovery of JDT3D, a LiDAR tracker with recurrent track queries.

Same phantom as experiments 1 and 2. The model runs on key frames (2 Hz), the
rate it was trained at. The attack covers K sweeps ending one sweep before a
key frame, so the next key frame, 0.5 s later, has no attacked sweep left in
its point queue: anything of the phantom seen from then on comes from the
track queries alone.

Each attack run starts from a snapshot of the clean run's state, taken just
before the first affected key frame. A control run does the same with no
attack; it must reproduce the clean run exactly.

Run:  conda activate reclat && python scripts/exp_03_jdt3d_recovery.py [--scenes all]
Output: results/tables/exp03_jdt3d_recovery/{frames,summary}_<timestamp>.{csv,json}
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
from reclat.attack import harvest_car, inject, place_in_free_space  # noqa: E402
from reclat.data import SceneStream, assemble  # noqa: E402
from reclat.jdt3d import JDT3DTracker  # noqa: E402
from reclat.paths import table_path, timestamp  # noqa: E402

DATAROOT = '/home/abdallah/data/nuscenes'
EXP = 'exp03_jdt3d_recovery'
NEAR = 2.5   # metres: an output box this close to the phantom centre is the phantom
SAME = 2.0   # metres: boxes this close in the two runs are the same object


def differing(a, c, skip_a=()):
    """Boxes of one run with no same-class box of the other within SAME metres."""
    def one_way(x, y, skip=()):
        n = 0
        for k in range(len(x.scores)):
            if k in skip:
                continue
            d = np.linalg.norm(y.boxes[:, :2] - x.boxes[k, :2], axis=1) if len(y.scores) else np.array([])
            if not ((d < SAME) & (y.labels == x.labels[k])).any():
                n += 1
        return n
    return one_way(a, c, skip_a), one_way(c, a)


def matched_change(a, c):
    """Largest score change and centre shift over boxes present in both runs."""
    ds, dx = 0.0, 0.0
    for k in range(len(a.scores)):
        if not len(c.scores):
            break
        d = np.linalg.norm(c.boxes[:, :2] - a.boxes[k, :2], axis=1)
        j = int(d.argmin())
        if d[j] < SAME and c.labels[j] == a.labels[k]:
            ds, dx = max(ds, abs(float(a.scores[k] - c.scores[j]))), max(dx, float(d[j]))
    return ds, dx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenes', nargs='+', default=['scene-0103'], help="scene names, or 'all'")
    ap.add_argument('--donor', default='scene-0061', help='scene the phantom car is taken from')
    ap.add_argument('--K', type=int, nargs='+', default=[1, 10])
    ap.add_argument('--attack-keys', type=int, nargs='+', default=[8, 16, 24],
                    help='the attack ends one sweep before these key frames (index within the scene)')
    ap.add_argument('--after', type=int, default=40, help='key frames to follow after the attack')
    args = ap.parse_args()

    nusc = NuScenes('v1.0-mini', DATAROOT, verbose=False)
    names = [s['name'] for s in nusc.scene]
    scenes = names if args.scenes == ['all'] else args.scenes
    trk = JDT3DTracker()
    car = harvest_car(nusc, names.index(args.donor))
    stamp, rows, summary = timestamp(), [], []

    def step(stream, clouds, i):
        pts = assemble(stream, i, clouds, n_sweeps=trk.n_sweeps, pc_range=trk.pc_range)
        f = stream.frames[i]
        return trk(pts, f.timestamp, f.lidar2global)

    for scene in scenes:
        stream = SceneStream(nusc, names.index(scene))
        keys = [i for i, f in enumerate(stream.frames) if f.is_key_frame and i >= trk.n_sweeps]
        clouds = {j: stream.load(j) for j in range(len(stream))}
        times = [f.timestamp for f in stream.frames]

        # clean run, with the state saved before every key frame
        trk.reset()
        clean, before = {}, {}
        for i in keys:
            before[i] = trk.get_state()
            clean[i] = step(stream, clouds, i)

        for a in args.attack_keys:
            if a >= len(keys) - 2:
                continue
            k0 = keys[a]
            follow = keys[a:a + 1 + args.after]
            try:
                phantom = place_in_free_space(car, clouds[k0], clean[k0].boxes[:, :2])
            except RuntimeError:
                print(f'{scene} key {a}: no free spot for the phantom, skipped')
                continue

            for K in [0] + args.K:      # K = 0 is the control: restore the state, no attack
                attacked = range(k0 - K, k0)
                atk_clouds, centers = inject(stream, clouds, phantom, k0, attacked) if K else (clouds, None)
                if centers is None:
                    _, centers = inject(stream, clouds, phantom, k0, range(0))
                first = next(i for i in keys if i >= (attacked.start if K else k0))
                trk.set_state(before[first])
                run_keys = [i for i in keys if first <= i <= follow[-1]]
                ph_ids, last_rep, last_rep04, last_mem, last_other, peak, drift = set(), None, None, None, None, 0.0, 0.0
                last_div, max_div, flips = None, 0.0, 0
                for i in run_keys:
                    out = step(stream, atk_clouds, i)
                    mem = trk.memory()
                    c = clean[i]
                    d = np.linalg.norm(out.boxes[:, :2] - centers[i][:2], axis=1) if len(out.scores) else np.array([])
                    dc = np.linalg.norm(c.boxes[:, :2] - centers[i][:2], axis=1) if len(c.scores) else np.array([])
                    near = [k for k in np.where(d < NEAR)[0]] if not (dc < NEAR).any() else []
                    if any(i - trk.n_sweeps <= j <= i for j in attacked):
                        ph_ids |= {out.ids[k] for k in near}
                    ph = [k for k in range(len(out.scores)) if out.ids[k] in ph_ids]
                    extra, missing = differing(out, c, skip_a=set(ph))
                    dscore, dshift = matched_change(out, c)
                    contaminated = sum(1 for j in range(i - trk.n_sweeps, i + 1) if j in attacked)
                    score = float(max((out.scores[k] for k in ph), default=0.0))
                    in_mem = [t for t in ph_ids if t in mem]
                    t_after = times[i] - times[k0 - 1] if K else times[i] - times[k0]
                    if contaminated:
                        peak = max(peak, score)
                    elif K:
                        if ph:
                            last_rep = t_after
                            drift = max(drift, max(float(np.linalg.norm(out.boxes[k, :2] - centers[i][:2])) for k in ph))
                        if score > 0.4:
                            last_rep04 = t_after
                        if in_mem:
                            last_mem = t_after
                    if (extra or missing) and not contaminated:
                        last_other = t_after
                        flips += 1
                    if not contaminated:
                        max_div = max(max_div, dscore)
                        if dscore > 1e-3 or extra or missing:
                            last_div = t_after
                    rows.append(dict(scene=scene, attack_key=a, K=K, frame=i, t_after_attack_s=round(t_after, 3),
                                     contaminated_sweeps=contaminated, phantom_reported=int(bool(ph)),
                                     phantom_score=round(score, 4), phantom_in_memory=int(bool(in_mem)),
                                     phantom_idle_frames=max((mem[t] for t in in_mem), default=0),
                                     phantom_offset_m=round(min((float(np.linalg.norm(out.boxes[k, :2] - centers[i][:2]))
                                                                 for k in ph), default=0.0), 2),
                                     other_extra=extra, other_missing=missing,
                                     max_score_change=round(dscore, 5), max_center_shift_m=round(dshift, 4),
                                     tracks_out=len(out.scores), tracks_out_clean=len(c.scores),
                                     queries_carried=len(mem)))
                res = dict(scene=scene, attack_key=a, K=K, attack_s=round(K * 0.05, 2),
                           phantom_range_m=round(float(np.hypot(*phantom.center[:2])), 1),
                           phantom_created=bool(ph_ids), peak_score_during_attack=round(peak, 3),
                           reported_s=round(last_rep, 2) if last_rep is not None else 0.0,
                           reported_above_0p4_s=round(last_rep04, 2) if last_rep04 is not None else 0.0,
                           in_memory_s=round(last_mem, 2) if last_mem is not None else 0.0,
                           other_tracks_differ_s=round(last_other, 2) if last_other is not None else 0.0,
                           output_differs_s=round(last_div, 2) if last_div is not None else 0.0,
                           max_score_change_after=round(max_div, 4), frames_with_track_flip=flips,
                           max_offset_m=round(drift, 2), followed_s=round(times[run_keys[-1]] - times[k0], 2))
                summary.append(res)
                tag = 'control' if K == 0 else f'K={K:2d}'
                print(f"{scene} key {a:2d} {tag:7s} created {int(res['phantom_created'])} peak {res['peak_score_during_attack']:.2f} "
                      f"| reported {res['reported_s']:.2f} s (>0.4: {res['reported_above_0p4_s']:.2f} s) "
                      f"| in memory {res['in_memory_s']:.2f} s | output differs until {res['output_differs_s']:.2f} s "
                      f"(max score change {res['max_score_change_after']:.3f}, flips {flips}) "
                      f"| followed {res['followed_s']:.1f} s", flush=True)

    frames_csv = table_path(EXP, 'frames', stamp, 'csv')
    with open(frames_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    json.dump(dict(timestamp=stamp, scenes=scenes, donor=car.source, phantom_points=len(car.points),
                   model='JDT3D f3', rate_hz=2, n_sweeps=trk.n_sweeps,
                   thresholds=dict(active=trk.rt.threshold, output=trk.rt.output_threshold,
                                   max_age_since_update=trk.rt.max_age_since_update),
                   runs=summary), open(table_path(EXP, 'summary', stamp, 'json'), 'w'), indent=2)
    print(f'wrote {frames_csv.parent}/{{frames,summary}}_{stamp}')


if __name__ == '__main__':
    main()
