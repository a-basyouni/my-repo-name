"""Is JDT3D working correctly inside our harness?

1. Reference: JDT3D's own test script on nuScenes mini val (run separately, see
   the log), which writes results_nusc_tracking.json and prints AMOTA.
2. Ours: the same two scenes through our replay harness and wrapper.
3. Compare the two box by box, and score ours with the same nuScenes tracking
   evaluation.

Run:  conda activate reclat && python scripts/check_02_jdt3d_accuracy.py
Output: results/tables/check02_jdt3d_accuracy/{ours_results,summary}_<timestamp>.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from pyquaternion import Quaternion

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
# JDT3D's fork of the devkit: the official one does not run with motmetrics 1.4
sys.path.insert(0, '/home/abdallah/code/nuscenes-devkit-trailab/python-sdk')
from nuscenes.nuscenes import NuScenes  # noqa: E402
from nuscenes.utils.splits import mini_val  # noqa: E402
from reclat.data import SceneStream, assemble  # noqa: E402
from reclat.jdt3d import TRACK_CLASSES, JDT3DTracker  # noqa: E402
from reclat.paths import table_path, timestamp  # noqa: E402

DATAROOT = '/home/abdallah/data/nuscenes'
EXP = 'check02_jdt3d_accuracy'
OFFICIAL = '/home/abdallah/code/_runs/jdt3d_official_mini/tracking/pred_instances_3d/results_nusc_tracking.json'
EVAL_OUT = '/home/abdallah/code/_runs/jdt3d_ours_mini_eval'


def to_nusc(out, l2g, token, seq):
    """Our LiDAR-frame boxes as nuScenes tracking results in the global frame."""
    R, t = l2g[:3, :3], l2g[:3, 3]
    q = Quaternion(matrix=R, rtol=1e-5, atol=1e-7)
    res = []
    for k in range(len(out.scores)):
        b = out.boxes[k]
        centre = R @ np.array([b[0], b[1], b[2] + b[5] / 2]) + t      # bottom centre -> gravity centre
        vel = R @ np.array([b[7], b[8], 0.0])
        name = TRACK_CLASSES[out.labels[k]]
        res.append(dict(sample_token=token, translation=centre.tolist(),
                        size=[float(b[4]), float(b[3]), float(b[5])],
                        rotation=(q * Quaternion(axis=[0, 0, 1], radians=float(b[6]))).elements.tolist(),
                        velocity=vel[:2].tolist(), tracking_name=name,
                        tracking_score=float(out.track_scores[k]),
                        tracking_id=f'{seq}-{out.ids[k].split("-")[1]}'))
    return res


def main():
    nusc = NuScenes('v1.0-mini', DATAROOT, verbose=False)
    names = [s['name'] for s in nusc.scene]
    trk = JDT3DTracker()
    ours = {}
    for seq, scene in enumerate(mini_val):
        stream = SceneStream(nusc, names.index(scene))
        clouds = {j: stream.load(j) for j in range(len(stream))}
        tok2sample = {nusc.get('sample', t)['data']['LIDAR_TOP']: t for t in
                      [s['token'] for s in nusc.sample if s['scene_token'] == nusc.scene[names.index(scene)]['token']]}
        trk.reset()
        for i, f in enumerate(stream.frames):
            if not f.is_key_frame:
                continue
            pts = assemble(stream, i, clouds, n_sweeps=trk.n_sweeps, pc_range=trk.pc_range)
            out = trk(pts, f.timestamp, f.lidar2global)
            ours[tok2sample[f.token]] = to_nusc(out, f.lidar2global, tok2sample[f.token], seq)

    official = json.load(open(OFFICIAL))['results']
    stamp = timestamp()
    ours_path = table_path(EXP, 'ours_results', stamp, 'json')
    json.dump(dict(meta=dict(use_camera=False, use_lidar=True, use_radar=False, use_map=False,
                             use_external=False), results=ours), open(ours_path, 'w'))

    # ---- box-by-box comparison ----
    n_off = n_ours = matched = 0
    dists, dscore, id_map, id_breaks = [], [], {}, 0
    per_frame_missing = []
    for token, off in official.items():
        mine = ours.get(token, [])
        n_off += len(off)
        n_ours += len(mine)
        used, miss = set(), 0
        for o in off:
            best, bd = None, 0.5
            for k, m in enumerate(mine):
                if k in used or m['tracking_name'] != o['tracking_name']:
                    continue
                d = float(np.linalg.norm(np.array(m['translation'][:2]) - np.array(o['translation'][:2])))
                if d < bd:
                    best, bd = k, d
            if best is None:
                miss += 1
                continue
            used.add(best)
            matched += 1
            dists.append(bd)
            dscore.append(abs(mine[best]['tracking_score'] - o['tracking_score']))
            if id_map.setdefault(o['tracking_id'], mine[best]['tracking_id']) != mine[best]['tracking_id']:
                id_breaks += 1
                id_map[o['tracking_id']] = mine[best]['tracking_id']
        per_frame_missing.append(miss)
    cmp = dict(frames=len(official), frames_in_ours=len(ours), official_boxes=n_off, our_boxes=n_ours,
               official_boxes_matched_in_ours=matched, share_matched=round(matched / n_off, 4),
               centre_distance_m=dict(median=round(float(np.median(dists)), 4),
                                      p95=round(float(np.percentile(dists, 95)), 4), max=round(max(dists), 4)),
               score_difference=dict(median=round(float(np.median(dscore)), 4),
                                     p95=round(float(np.percentile(dscore, 95)), 4), max=round(max(dscore), 4)),
               track_id_disagreements=id_breaks)
    print(json.dumps(cmp, indent=2))

    # ---- nuScenes tracking evaluation of ours ----
    from nuscenes.eval.common.config import config_factory
    from nuscenes.eval.tracking.evaluate import TrackingEval
    ev = TrackingEval(config=config_factory('tracking_nips_2019'), result_path=str(ours_path),
                      eval_set='mini_val', output_dir=EVAL_OUT, nusc_version='v1.0-mini',
                      nusc_dataroot=DATAROOT, verbose=False)
    m = ev.main()
    keep = ['amota', 'amotp', 'recall', 'mota', 'motp', 'ids', 'frag', 'tp', 'fp', 'fn']
    our_metrics = {k: round(float(m[k]), 4) for k in keep}
    print('ours:', our_metrics)
    json.dump(dict(timestamp=stamp, scenes=mini_val, official_results=OFFICIAL,
                   official_metrics_from_log=dict(amota=0.727, amotp=0.645, recall=0.757, mota=0.722,
                                                  motp=0.299, ids=7, frag=4, tp=2931, fp=134, fn=731),
                   our_metrics=our_metrics, box_comparison=cmp),
              open(table_path(EXP, 'summary', stamp, 'json'), 'w'), indent=2)
    print('wrote', ours_path.parent)


if __name__ == '__main__':
    main()
