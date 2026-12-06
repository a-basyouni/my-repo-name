"""Evaluated fused-defense system (reviewer R3 #7).

The hybrid OR-for-VRU rule has its own precision/recall, which is not the same as
CenterPoint's alone. This measures, on a clean subset, the VRU (motorcycle+bicycle)
detection precision/recall and false positives per frame for JDT3D alone,
CenterPoint alone, and the hybrid union (report a VRU if either reports one,
deduplicated within 2 m), plus per-frame runtime. Combined with the erasure rates
measured elsewhere, this fills the defense system table. Models are loaded one at
a time to avoid holding both on the GPU.

Run:  conda activate reclat && python scripts/exp_14_fused_defense.py \
          --version v1.0-trainval --dataroot ~/data/nuscenes_trainval --n-scenes 10
Output: results/tables/exp14_fused_defense/summary_<ts>.json
"""
import argparse
import csv as _csv
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from nuscenes.nuscenes import NuScenes

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from reclat.data import SceneStream, assemble  # noqa: E402
from reclat.paths import table_path, timestamp  # noqa: E402

TWO_CAT = {'vehicle.motorcycle', 'vehicle.bicycle'}
TWO_CP = {'motorcycle', 'bicycle'}
TWO_JD = {'motorcycle', 'bicycle'}
MATCH = 2.0
CP_THR, CP_THRS = 0.3, (0.2, 0.3, 0.4)     # CenterPoint VRU reporting threshold for the safety net


def gt_xy(nusc, stream, i):
    sd = nusc.get('sample_data', stream.frames[i].token)
    samp = nusc.get('sample', sd['sample_token'])
    return [np.array(nusc.get('sample_annotation', a)['translation'][:2])
            for a in samp['anns'] if nusc.get('sample_annotation', a)['category_name'] in TWO_CAT]


def pr(preds_per_frame, gts_per_frame):
    tp = fp = fn = 0
    for preds, g in zip(preds_per_frame, gts_per_frame):
        used = set()
        for p in preds:
            best, bi = MATCH, -1
            for k, gg in enumerate(g):
                if k in used:
                    continue
                d = float(np.linalg.norm(p - gg))
                if d < best:
                    best, bi = d, k
            if bi >= 0:
                used.add(bi); tp += 1
            else:
                fp += 1
        fn += len(g) - len(used)
    nf = len(gts_per_frame)
    return dict(precision=round(tp / max(tp + fp, 1), 3), recall=round(tp / max(tp + fn, 1), 3),
                fp_per_frame=round(fp / max(nf, 1), 3), tp=tp, fp=fp, fn=fn)


def dedup(a, b):
    """Union of two box lists, dropping b-boxes within MATCH of an a-box."""
    out = list(a)
    for p in b:
        if not a or min(float(np.linalg.norm(p - q)) for q in a) >= MATCH:
            out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--version', default='v1.0-trainval')
    ap.add_argument('--dataroot', default='/home/abdallah/data/nuscenes_trainval')
    ap.add_argument('--n-scenes', type=int, default=10)
    ap.add_argument('--all-val', action='store_true', help='all 150 validation scenes')
    args = ap.parse_args()
    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    names = [s['name'] for s in nusc.scene]
    vic = list(_csv.DictReader(open(ROOT / 'results/tables/exp06_jdt3d_optimized_attack'
                                    / 'victims_20261120_124924.csv')))
    order = []
    for r in vic:
        if r['scene'] not in order:
            order.append(r['scene'])
    scenes = order[:args.n_scenes]
    if args.all_val:
        from nuscenes.utils.splits import val
        scenes = list(val)

    # frame keys per scene (fixed), and GT
    frames, gts = {}, {}
    for scene in scenes:
        stream = SceneStream(nusc, names.index(scene))
        keys = [i for i, f in enumerate(stream.frames) if f.is_key_frame and i >= 10]
        frames[scene] = (stream, keys)
        gts[scene] = [gt_xy(nusc, stream, i) for i in keys]

    # ---- Phase 1: JDT3D ----
    from reclat.jdt3d import TRACK_CLASSES, JDT3DTracker
    trk = JDT3DTracker()
    jd_boxes, tj, nf = {}, 0.0, 0
    for scene in scenes:
        stream, keys = frames[scene]
        clouds = {j: stream.load(j) for j in range(len(stream))}
        trk.reset()
        bx = []
        for i in keys:
            pts = assemble(stream, i, clouds, n_sweeps=trk.n_sweeps, pc_range=trk.pc_range)
            t0 = time.time(); out = trk(pts, stream.frames[i].timestamp, stream.frames[i].lidar2global)
            tj += time.time() - t0; nf += 1
            T = stream.frames[i].lidar2global
            m = [TRACK_CLASSES[int(l)] in TWO_JD and s >= 0.4 for l, s in zip(out.labels, out.scores)]
            g = (out.boxes[m, :3] @ T[:3, :3].T + T[:3, 3])[:, :2] if any(m) else np.zeros((0, 2))
            bx.append([g[k] for k in range(len(g))])
        jd_boxes[scene] = bx
    del trk
    gc.collect(); torch.cuda.empty_cache()

    # ---- Phase 2: CenterPoint ----
    from reclat.model import CLASSES, Detector
    det = Detector()
    cp_boxes, tc = {}, 0.0
    for scene in scenes:
        stream, keys = frames[scene]
        clouds = {j: stream.load(j) for j in range(len(stream))}
        bx = []
        for i in keys:
            pts = assemble(stream, i, clouds)
            t0 = time.time(); d = det(pts); tc += time.time() - t0
            T = stream.frames[i].lidar2global
            m = np.array([CLASSES[int(l)] in TWO_CP for l in d.labels]) & (d.scores >= min(CP_THRS))
            g = (d.boxes[m, :3] @ T[:3, :3].T + T[:3, 3])[:, :2] if m.any() else np.zeros((0, 2))
            bx.append([(g[k], float(d.scores[m][k])) for k in range(len(g))])
        cp_boxes[scene] = bx

    # flatten
    def flat(bd):
        return [f for scene in scenes for f in bd[scene]]
    gt_f = [f for scene in scenes for f in gts[scene]]
    jd_f = flat(jd_boxes)
    cut = lambda t: [[p for p, s in f if s >= t] for f in flat(cp_boxes)]
    by_thr = {str(t): dict(centerpoint=pr(cut(t), gt_f),
                           hybrid_or=pr([dedup(a, b) for a, b in zip(jd_f, cut(t))], gt_f)) for t in CP_THRS}
    cp_f = cut(CP_THR)
    hy_f = [dedup(a, b) for a, b in zip(jd_f, cp_f)]

    summary = dict(timestamp=timestamp(), n_scenes=len(scenes), n_key_frames=nf, cp_threshold=CP_THR,
                   runtime_ms_per_frame=dict(jdt3d=round(1000 * tj / max(nf, 1), 1),
                                             centerpoint=round(1000 * tc / max(nf, 1), 1),
                                             hybrid=round(1000 * (tj + tc) / max(nf, 1), 1)),
                   clean_vru_by_cp_threshold=by_thr,
                   clean_vru=dict(jdt3d=pr(jd_f, gt_f), centerpoint=pr(cp_f, gt_f),
                                  hybrid_or=pr(hy_f, gt_f)),
                   note='clean VRU detection precision/recall; hybrid = union of JDT3D and '
                        'CenterPoint, deduped within 2 m; combine with erasure rates for the system table')
    stamp = summary['timestamp']
    json.dump(summary, open(table_path('exp14_fused_defense', 'summary', stamp, 'json'), 'w'), indent=2)
    print(json.dumps(summary, indent=2))
    print(f"wrote {table_path('exp14_fused_defense', 'summary', stamp, 'json')}")


if __name__ == '__main__':
    main()
