"""Ground-truth support for the temporal-attack victims.

Our temporal experiments select victims as *clean-tracker hypotheses* (persistent
two-wheeler outputs). A reviewer's concern (cf. the paper's 9/21 GT-supported
hypotheses) is that prolonging the disappearance of an UNMATCHED hypothesis does
not establish hiding a real road user. This script tags each victim with whether
a nuScenes ground-truth two-wheeler annotation actually exists at the attack
keyframe, so the GT-matched subset can be reported as the primary population.

For each scene it reproduces exp_42's victim selection (clean pass + persistent
two-wheeler within the attack window), then at the attack keyframe k0 pulls the
GT boxes via nusc.get_sample_data (already in the LiDAR frame = the tracker's
output frame) and matches each victim centre to the nearest GT two-wheeler.

Pure CPU except the clean tracker pass; run AFTER the GPU search job frees the
device to avoid OOM contention.

Run: conda activate reclat && python scripts/gt_support.py \
        --scenes <same list> --version v1.0-trainval --dataroot /home/abdallah/data/nuscenes_trainval
Output: results/tables/gt_support/{victims,summary}_<ts>.{csv,json}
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

DATAROOT = '/home/abdallah/data/nuscenes'
EXP = 'gt_support'
VRU = ('motorcycle', 'bicycle')
# nuScenes detection category names that count as a two-wheeler GT object
GT_VRU = ('vehicle.motorcycle', 'vehicle.bicycle')
MATCH = 2.0   # centre-distance threshold (m); nuScenes detection metric uses 2.0


def gt_twowheelers(nusc, sample_data_token):
    """GT two-wheeler boxes at a keyframe, in the LiDAR sensor frame.

    get_sample_data returns boxes already transformed into the sensor frame,
    which is the same frame the tracker reports its boxes in.
    """
    _, boxes, _ = nusc.get_sample_data(sample_data_token)
    out = []
    for b in boxes:
        cat = b.name  # detection/category name
        if cat.startswith('vehicle.motorcycle') or cat.startswith('vehicle.bicycle'):
            out.append((np.array(b.center[:2], dtype=np.float32),
                        'motorcycle' if 'motorcycle' in cat else 'bicycle'))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenes', nargs='+', default=['scene-0003'])
    ap.add_argument('--attack-key', type=int, default=16)
    ap.add_argument('--span', type=int, default=9)
    ap.add_argument('--after', type=int, default=3)
    ap.add_argument('--match', type=float, default=MATCH)
    ap.add_argument('--dataroot', default=DATAROOT)
    ap.add_argument('--version', default='v1.0-mini')
    args = ap.parse_args()

    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    names = [s['name'] for s in nusc.scene]
    scenes = names if args.scenes == ['all'] else args.scenes
    trk = JDT3DTracker()
    stamp, rows = timestamp(), []
    a, span, after = args.attack_key, args.span, args.after

    for scene in scenes:
        stream = SceneStream(nusc, names.index(scene))
        keys = [i for i, f in enumerate(stream.frames) if f.is_key_frame and i >= trk.n_sweeps]
        if a + span + after >= len(keys):
            continue
        clouds = {j: stream.load(j) for j in range(len(stream))}
        cache = {}

        def assemble_clean(i):
            if i not in cache:
                cache[i] = assemble(stream, i, clouds, n_sweeps=trk.n_sweeps, pc_range=trk.pc_range)
            return cache[i]

        trk.reset()
        clean = {}
        for i in keys:
            f = stream.frames[i]
            clean[i] = trk(assemble_clean(i), f.timestamp, f.lidar2global)

        k0 = keys[a]
        window = keys[a:a + span + after]
        c0 = clean[k0]
        gts = gt_twowheelers(nusc, stream.frames[k0].token)

        for k in range(len(c0.scores)):
            if TRACK_CLASSES[int(c0.labels[k])] not in VRU:
                continue
            if np.hypot(*c0.boxes[k, :2]) > 50:
                continue
            vid = c0.ids[k]
            if any(vid not in clean[i].ids for i in window):
                continue
            vxy = c0.boxes[k, :2].astype(float)
            vclass = TRACK_CLASSES[int(c0.labels[k])]
            # nearest GT two-wheeler
            gd, gcat = 9e9, ''
            for (gxy, gc) in gts:
                d = float(np.hypot(*(vxy - gxy)))
                if d < gd:
                    gd, gcat = d, gc
            supported = int(gd <= args.match)
            rows.append(dict(scene=scene, victim=vid, victim_class=vclass,
                             victim_x=round(float(vxy[0]), 2), victim_y=round(float(vxy[1]), 2),
                             victim_range_m=round(float(np.hypot(*vxy)), 1),
                             gt_supported=supported,
                             gt_dist_m=round(gd, 2) if gd < 9e9 else '',
                             gt_class=gcat if supported else ''))
            print(f"{scene} {vid[:8]} {vclass:10s} rng {np.hypot(*vxy):3.0f}m "
                  f"gt_supported={supported} gt_dist={gd:.2f} ngt={len(gts)}", flush=True)

    if rows:
        with open(table_path(EXP, 'victims', stamp, 'csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    n = len(rows)
    sup = sum(r['gt_supported'] for r in rows)
    by_cls = {}
    for c in VRU:
        v = [r for r in rows if r['victim_class'] == c]
        by_cls[c] = dict(n=len(v), gt_supported=sum(r['gt_supported'] for r in v))
    summ = dict(timestamp=stamp, version=args.version, match_m=args.match,
                n_victims=n, gt_supported=sup,
                gt_support_rate=round(sup / n, 3) if n else 0.0, by_class=by_cls)
    json.dump(summ, open(table_path(EXP, 'summary', stamp, 'json'), 'w'), indent=2)
    print('\nGT-support summary:', json.dumps(summ, indent=1))
    print(f"wrote {table_path(EXP, 'summary', stamp, 'json').parent}/*_{stamp}")


if __name__ == '__main__':
    main()
