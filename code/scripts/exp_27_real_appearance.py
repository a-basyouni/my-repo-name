"""Phase 2 (decisive): is the decoy's temporal-inconsistency signature distinguishable from a real
object entering the sensor's view?

exp_26 showed our decoy is flagged by an ADoPT-style temporal detector at its FIRST sweep
(inconsistency 0.985, 100% of victims) and not after (~0.2). The open question: is that appearance
spike special, or is it the generic "new object" signal? If a real car entering view also spikes to
~0.9+, the detector cannot distinguish the attack, and resetting on it means resetting on every
benign appearance -- so detect-during-spoof-and-reset is not a free defense.

Here we measure, with the SAME detector and metric as exp_26, real GT vehicles' sweep-to-sweep
inconsistency, split by whether the vehicle is NEWLY ENTERING (its instance was not annotated at the
previous key frame) or PERSISTING. Comparable to the decoy's appearance (0.985) vs persistence (0.2).

CPU only. Uses nuScenes GT boxes + points_in_box.

Run: conda activate reclat && python scripts/exp_27_real_appearance.py \
        --version v1.0-trainval --dataroot ~/data/nuscenes_trainval
Output: results/tables/exp27_real_appearance/{cases,summary}_<ts>.{csv,json}
"""
import argparse
import csv as _csv
import json
import sys
from pathlib import Path

import numpy as np
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.geometry_utils import points_in_box
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from reclat.data import SceneStream  # noqa: E402
from reclat.paths import table_path, timestamp  # noqa: E402

EXP = 'exp27_real_appearance'
DET_CSV = ROOT / 'results/tables/exp06_jdt3d_optimized_attack/victims_20261120_124924.csv'  # full-150-val E1 pool
THRESH = 0.3            # m: same as exp_26
MIN_PTS = 15           # ignore boxes with too few points to be meaningful
VEHICLE = {'vehicle.car', 'vehicle.truck', 'vehicle.bus.rigid', 'vehicle.construction'}


def inconsistency(cur_xyz, prev_xyz_comp):
    if len(cur_xyz) < MIN_PTS or len(prev_xyz_comp) == 0:
        return None
    d, _ = cKDTree(prev_xyz_comp).query(cur_xyz, k=1)
    return float(np.mean(d > THRESH))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--version', default='v1.0-trainval')
    ap.add_argument('--dataroot', default='/home/abdallah/data/nuscenes_trainval')
    args = ap.parse_args()
    scenes = sorted({r['scene'] for r in _csv.DictReader(open(DET_CSV)) if int(r['best_frames_below_active']) > 0})
    print(f'{len(scenes)} erased scenes', flush=True)

    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    names = [s['name'] for s in nusc.scene]

    cases = []
    for scene in scenes:
        stream = SceneStream(nusc, names.index(scene))
        key_idx = [i for i, f in enumerate(stream.frames) if f.is_key_frame and i >= 1]
        clouds = {}
        for i in key_idx:
            # current key-frame sweep and its immediate predecessor sweep
            if i - 1 < 0:
                continue
            sd = nusc.get('sample_data', stream.frames[i].token)
            samp = nusc.get('sample', sd['sample_token'])
            prev_samp = nusc.get('sample', samp['prev']) if samp['prev'] else None
            prev_insts = set() if prev_samp is None else {
                nusc.get('sample_annotation', a)['instance_token'] for a in prev_samp['anns']}

            if i not in clouds:
                clouds[i] = stream.load(i)
            if (i - 1) not in clouds:
                clouds[i - 1] = stream.load(i - 1)
            cur = clouds[i]
            T = stream.transform(i - 1, i)
            prev_comp = clouds[i - 1][:, :3] @ T[:3, :3].T + T[:3, 3]
            tree = cKDTree(prev_comp)

            # GT boxes in the lidar frame of this key frame
            _, boxes, _ = nusc.get_sample_data(stream.frames[i].token)
            for box in boxes:
                ann = nusc.get('sample_annotation', box.token)
                if ann['category_name'] not in VEHICLE:
                    continue
                mask = points_in_box(box, cur[:, :3].T)
                box_xyz = cur[mask][:, :3]
                if len(box_xyz) < MIN_PTS:
                    continue
                d, _ = tree.query(box_xyz, k=1)
                inc = float(np.mean(d > THRESH))
                entering = int(ann['instance_token'] not in prev_insts)
                cases.append(dict(scene=scene, key_frame=i, instance=ann['instance_token'][:8],
                                  n_pts=int(len(box_xyz)), entering=entering,
                                  inconsistency=round(inc, 3), flagged=int(inc > 0.5)))
        print(f"  {scene} done ({len([c for c in cases if c['scene']==scene])} car-boxes)", flush=True)

    ent = [c['inconsistency'] for c in cases if c['entering']]
    per = [c['inconsistency'] for c in cases if not c['entering']]
    stamp = timestamp()
    summary = dict(timestamp=stamp, thresh_m=THRESH, n_car_boxes=len(cases),
                   entering=dict(n=len(ent), inconsistency_mean=round(float(np.mean(ent)), 3) if ent else None,
                                 inconsistency_median=round(float(np.median(ent)), 3) if ent else None,
                                 frac_flagged=round(float(np.mean([i > 0.5 for i in ent])), 3) if ent else None),
                   persisting=dict(n=len(per), inconsistency_mean=round(float(np.mean(per)), 3) if per else None,
                                   inconsistency_median=round(float(np.median(per)), 3) if per else None,
                                   frac_flagged=round(float(np.mean([i > 0.5 for i in per])), 3) if per else None),
                   decoy_reference=dict(appearance=0.985, persistence=0.20),
                   note='Real GT vehicles, same ADoPT-style detector/metric as exp_26. If entering real '
                        'cars match the decoy appearance (~0.9+) and persisting cars match decoy '
                        'persistence (~0.2), the decoy is indistinguishable from benign appearances, so '
                        'detect-and-reset keyed to temporal inconsistency fires on every entering object.')
    if cases:
        with open(table_path(EXP, 'cases', stamp, 'csv'), 'w', newline='') as f:
            w = _csv.DictWriter(f, fieldnames=list(cases[0])); w.writeheader(); w.writerows(cases)
    json.dump(summary, open(table_path(EXP, 'summary', stamp, 'json'), 'w'), indent=2)
    print(json.dumps(summary, indent=2))
    print(f"wrote {table_path(EXP, 'summary', stamp, 'json')}")


if __name__ == '__main__':
    main()
