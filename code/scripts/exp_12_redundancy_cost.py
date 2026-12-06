"""Cost of the cross-paradigm redundancy defense (reviewer Q5).

The defense adds a stateless CenterPoint branch as a vulnerable-road-user safety
net (report a road user if either tracker sees it). Its cost is the stateless
branch's precision on VRUs (extra false positives), its benefit is recall (it
reports VRUs the query tracker would lose), and the compute of a second model.
This measures CenterPoint's VRU (motorcycle+bicycle) detection precision/recall
against nuScenes ground truth on a clean subset, at a few reporting thresholds,
plus its per-frame inference time. JDT3D's VRU recall/precision from the full-val
tracking eval are cited for context in the paper.

Run:  conda activate reclat && python scripts/exp_12_redundancy_cost.py \
          --version v1.0-trainval --dataroot ~/data/nuscenes_trainval --n-scenes 15
Output: results/tables/exp12_redundancy_cost/summary_<ts>.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from nuscenes.nuscenes import NuScenes

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from reclat.data import SceneStream, assemble  # noqa: E402
from reclat.model import CLASSES, Detector  # noqa: E402
from reclat.paths import table_path, timestamp  # noqa: E402

TWO_CAT = {'vehicle.motorcycle', 'vehicle.bicycle'}
TWO_CLS = {'motorcycle', 'bicycle'}
MATCH = 2.0
THRESHOLDS = [0.2, 0.3, 0.4]


def gt_two_wheelers(nusc, stream, i):
    sd = nusc.get('sample_data', stream.frames[i].token)
    samp = nusc.get('sample', sd['sample_token'])
    out = []
    for a in samp['anns']:
        ann = nusc.get('sample_annotation', a)
        if ann['category_name'] in TWO_CAT:
            out.append(np.array(ann['translation'][:2]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--version', default='v1.0-trainval')
    ap.add_argument('--dataroot', default='/home/abdallah/data/nuscenes_trainval')
    ap.add_argument('--n-scenes', type=int, default=15)
    args = ap.parse_args()
    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    names = [s['name'] for s in nusc.scene]
    det = Detector()

    # a fixed subset of val scenes (reuse the two-wheeler attack scene list)
    import csv as _csv
    vic = list(_csv.DictReader(open(ROOT / 'results/tables/exp06_jdt3d_optimized_attack'
                                      / 'victims_20261120_124924.csv')))
    scene_order = []
    for r in vic:
        if r['scene'] not in scene_order:
            scene_order.append(r['scene'])
    scenes = scene_order[:args.n_scenes]

    tp = {t: 0 for t in THRESHOLDS}; fp = {t: 0 for t in THRESHOLDS}; fn = {t: 0 for t in THRESHOLDS}
    tsum, nframes = 0.0, 0
    for scene in scenes:
        stream = SceneStream(nusc, names.index(scene))
        keys = [i for i, f in enumerate(stream.frames) if f.is_key_frame and i >= 10]
        clouds = {j: stream.load(j) for j in range(len(stream))}
        for i in keys:
            pts = assemble(stream, i, clouds)
            t0 = time.time(); d = det(pts); tsum += time.time() - t0; nframes += 1
            T = stream.frames[i].lidar2global
            # CenterPoint VRU detections -> global xy, with scores
            m = np.array([CLASSES[int(l)] in TWO_CLS for l in d.labels])
            pxy = (d.boxes[m, :3] @ T[:3, :3].T + T[:3, 3])[:, :2] if m.any() else np.zeros((0, 2))
            psc = d.scores[m] if m.any() else np.zeros(0)
            g = gt_two_wheelers(nusc, stream, i)
            for t in THRESHOLDS:
                keep = psc >= t
                preds = pxy[keep]
                used = set()
                hit = 0
                for p in preds:
                    best, bi = MATCH, -1
                    for k, gg in enumerate(g):
                        if k in used:
                            continue
                        dd = float(np.linalg.norm(p - gg))
                        if dd < best:
                            best, bi = dd, k
                    if bi >= 0:
                        used.add(bi); hit += 1
                    else:
                        fp[t] += 1
                tp[t] += hit
                fn[t] += len(g) - hit

    res = {}
    for t in THRESHOLDS:
        prec = tp[t] / max(tp[t] + fp[t], 1)
        rec = tp[t] / max(tp[t] + fn[t], 1)
        res[f'{t:.1f}'] = dict(precision=round(prec, 3), recall=round(rec, 3),
                               fp_per_frame=round(fp[t] / max(nframes, 1), 3),
                               tp=tp[t], fp=fp[t], fn=fn[t])
    summary = dict(timestamp=timestamp(), model='centerpoint', n_scenes=len(scenes), n_key_frames=nframes,
                   ms_per_frame=round(1000 * tsum / max(nframes, 1), 1),
                   vru_detection_by_threshold=res,
                   note='CenterPoint VRU (motorcycle+bicycle) detection vs GT on clean subset; '
                        'this is the safety-net cost (precision) and benefit (recall) of the redundancy defense')
    stamp = summary['timestamp']
    json.dump(summary, open(table_path('exp12_redundancy_cost', 'summary', stamp, 'json'), 'w'), indent=2)
    print(json.dumps(summary, indent=2))
    print(f"wrote {table_path('exp12_redundancy_cost', 'summary', stamp, 'json')}")


if __name__ == '__main__':
    main()
