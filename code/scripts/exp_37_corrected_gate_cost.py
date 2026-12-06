"""exp_37 -- Clean-data cost of the CORRECTED consistency gate.

exp_36 showed a consistency gate reading the CURRENT decode (cache_bboxes/cache_logits), instead of
the stale ti.bboxes/ti.labels, recovers 67% of attacked victims with no 2nd model. The deciding
question for the defense conclusion: on CLEAN data, does "restore any suppressed established track
that still has fresh point support" flood false positives (tanking precision/AMOTA), or is it cheap?

We run clean val scenes with the gate OFF (stock output), and separately compute what the corrected
gate WOULD restore each frame (suppressed track queries, at their current-decode position/class, with
>= cg_min_pts points within cg_radius). We match stock tracks and restored tracks to nuScenes GT and
report, per frame: stock precision/recall and the restorations' true-positive vs false-positive rate
-- i.e. the gate's recall benefit and its precision cost.

Run: conda activate reclat && python scripts/exp_37_corrected_gate_cost.py [--n-scenes 30]
Output: results/tables/exp37_corrected_gate_cost/summary_<ts>.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from reclat.data import SceneStream, assemble  # noqa: E402
from reclat.jdt3d import TRACK_CLASSES, JDT3DTracker  # noqa: E402
from reclat.paths import table_path, timestamp  # noqa: E402

CG_RADIUS, CG_MIN_PTS, TAU = 1.6, 6, 0.4
VRU = {'motorcycle', 'bicycle'}
CAT2CLS = {
    'vehicle.car': 'car', 'vehicle.truck': 'truck', 'vehicle.bus.bendy': 'bus',
    'vehicle.bus.rigid': 'bus', 'vehicle.trailer': 'trailer', 'vehicle.motorcycle': 'motorcycle',
    'vehicle.bicycle': 'bicycle', 'human.pedestrian.adult': 'pedestrian',
    'human.pedestrian.child': 'pedestrian', 'human.pedestrian.construction_worker': 'pedestrian',
    'human.pedestrian.police_officer': 'pedestrian',
}


def match(pred, gt, rad=2.0):
    """Greedy position+class match. pred/gt: list of (x, y, cls). Returns (tp, fp, fn, tp_is)."""
    used = set()
    tp = 0
    tp_flags = [False] * len(pred)
    for g in gt:
        best, bd = None, rad
        for k, p in enumerate(pred):
            if k in used or p[2] != g[2]:
                continue
            d = float(np.hypot(p[0] - g[0], p[1] - g[1]))
            if d < bd:
                best, bd = k, d
        if best is not None:
            used.add(best)
            tp += 1
            tp_flags[best] = True
    fp = len(pred) - tp
    fn = len(gt) - tp
    return tp, fp, fn, tp_flags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-scenes', type=int, default=30)
    ap.add_argument('--version', default='v1.0-trainval')
    ap.add_argument('--dataroot', default='/home/abdallah/data/nuscenes_trainval')
    args = ap.parse_args()

    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.splits import val as VAL_SPLIT
    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    names = [s['name'] for s in nusc.scene]
    avail = [s for s in VAL_SPLIT if s in names]
    scenes = avail[:args.n_scenes]

    trk = JDT3DTracker()           # gate OFF; we compute restorations ourselves
    stash = {}
    orig_fs = trk.model.frame_summarization

    def wrapped_fs(ti, tracking=True):
        try:
            stash['cache_xy'] = ti.cache_bboxes[:, :2].detach().cpu().numpy()
            stash['cache_cls'] = ti.cache_logits[:, :len(TRACK_CLASSES)].sigmoid().detach().cpu().numpy()
            stash['obj'] = ti.obj_idxes.detach().cpu().numpy()
            stash['track'] = (ti.track_query_mask.detach().cpu().numpy().astype(bool)
                              if hasattr(ti, 'track_query_mask') else np.ones(len(ti), bool))
        except Exception as e:
            stash['err'] = str(e)
        return orig_fs(ti, tracking)
    trk.model.frame_summarization = wrapped_fs

    def would_restore(points, out_xy):
        """Corrected-gate restorations this frame: (x, y, cls) for suppressed established track
        queries with fresh point support at their current decode."""
        res = []
        if 'cache_xy' not in stash:
            return res
        xy, cls, obj, trackm = stash['cache_xy'], stash['cache_cls'], stash['obj'], stash['track']
        pxy = points[:, :2]
        for k in range(len(xy)):
            if not trackm[k] or int(obj[k]) < 0:
                continue
            p = xy[k]
            if len(out_xy) and float(((out_xy - p) ** 2).sum(1).min()) < 4.0:   # already reported (<2 m)
                continue
            if int((((pxy - p) ** 2).sum(1) < CG_RADIUS ** 2).sum()) < CG_MIN_PTS:
                continue
            res.append((float(p[0]), float(p[1]), TRACK_CLASSES[int(cls[k].argmax())]))
        return res

    def gt_lidar(token, l2g):
        g2l = np.linalg.inv(l2g)
        out = []
        for ann_t in nusc.get('sample', token)['anns']:
            a = nusc.get('sample_annotation', ann_t)
            c = CAT2CLS.get(a['category_name'])
            if c is None:
                continue
            p = g2l[:3, :3] @ np.array(a['translation']) + g2l[:3, 3]
            out.append((float(p[0]), float(p[1]), c))
        return out

    agg = dict(frames=0,
               stock_tp=0, stock_fp=0, stock_fn=0,
               rest_n=0, rest_tp=0, rest_fp=0,
               stock_tp_vru=0, stock_fn_vru=0, rest_tp_vru=0, rest_fp_vru=0)
    tok2sample = {}
    for scene in scenes:
        si = names.index(scene)
        stream = SceneStream(nusc, si)
        clouds = {j: stream.load(j) for j in range(len(stream))}
        samples = [s['token'] for s in nusc.sample if s['scene_token'] == nusc.scene[si]['token']]
        t2s = {nusc.get('sample', t)['data']['LIDAR_TOP']: t for t in samples}
        trk.reset()
        for i, f in enumerate(stream.frames):
            if not f.is_key_frame or f.token not in t2s:
                continue
            pts = assemble(stream, i, clouds, n_sweeps=trk.n_sweeps, pc_range=trk.pc_range)
            out = trk(pts, f.timestamp, f.lidar2global)
            out_xy = out.boxes[:, :2] if len(out.boxes) else np.zeros((0, 2))
            stock = [(float(b[0]), float(b[1]), TRACK_CLASSES[out.labels[k]]) for k, b in enumerate(out.boxes)]
            rest = would_restore(pts, out_xy)
            gt = gt_lidar(t2s[f.token], f.lidar2global)

            s_tp, s_fp, s_fn, _ = match(stock, gt)
            # restorations vs GT not already matched by stock: match restored to the stock-missed GT
            # (a restored box that recovers a GT the stock missed is a TP gain; else an FP)
            _, _, _, s_flags = match(stock, gt)
            matched_gt = set()
            tmp_used = set()
            for g_i, g in enumerate(gt):
                for k, p in enumerate(stock):
                    if k in tmp_used or p[2] != g[2]:
                        continue
                    if np.hypot(p[0] - g[0], p[1] - g[1]) < 2.0:
                        tmp_used.add(k); matched_gt.add(g_i); break
            gt_missed = [g for g_i, g in enumerate(gt) if g_i not in matched_gt]
            r_tp, r_fp, _, r_flags = match(rest, gt_missed)

            agg['frames'] += 1
            agg['stock_tp'] += s_tp; agg['stock_fp'] += s_fp; agg['stock_fn'] += s_fn
            agg['rest_n'] += len(rest); agg['rest_tp'] += r_tp; agg['rest_fp'] += r_fp
            agg['stock_tp_vru'] += sum(1 for g in gt if g[2] in VRU) - sum(1 for g in gt_missed if g[2] in VRU)
            agg['stock_fn_vru'] += sum(1 for g in gt_missed if g[2] in VRU)
            agg['rest_tp_vru'] += sum(1 for k, p in enumerate(rest) if r_flags[k] and p[2] in VRU)
            agg['rest_fp_vru'] += sum(1 for k, p in enumerate(rest) if not r_flags[k] and p[2] in VRU)
        print(f"  {scene}: frames={agg['frames']}", flush=True)

    F = max(agg['frames'], 1)
    def pr(tp, fp, fn):
        return dict(precision=round(tp / max(tp + fp, 1), 4), recall=round(tp / max(tp + fn, 1), 4))
    stock_recall_den = agg['stock_tp'] + agg['stock_fn']
    report = dict(
        n_scenes=len(scenes), frames=agg['frames'],
        stock=dict(tp=agg['stock_tp'], fp=agg['stock_fp'], fn=agg['stock_fn'], **pr(agg['stock_tp'], agg['stock_fp'], agg['stock_fn'])),
        gate_restorations=dict(
            per_frame=round(agg['rest_n'] / F, 3),
            tp_per_frame=round(agg['rest_tp'] / F, 3),
            fp_per_frame=round(agg['rest_fp'] / F, 3),
            restoration_precision=round(agg['rest_tp'] / max(agg['rest_tp'] + agg['rest_fp'], 1), 4),
            recall_gain_abs=round(agg['rest_tp'] / max(stock_recall_den, 1), 4)),
        vru=dict(stock_tp=agg['stock_tp_vru'], stock_fn=agg['stock_fn_vru'],
                 restored_tp=agg['rest_tp_vru'], restored_fp=agg['rest_fp_vru'],
                 recall_before=round(agg['stock_tp_vru'] / max(agg['stock_tp_vru'] + agg['stock_fn_vru'], 1), 4),
                 recall_after=round((agg['stock_tp_vru'] + agg['rest_tp_vru']) /
                                    max(agg['stock_tp_vru'] + agg['stock_fn_vru'], 1), 4)),
        note=('Clean val, gate OFF for the stock output; corrected-gate restorations computed per '
              'frame (suppressed track queries at current decode with >=6 pts in 1.6 m). '
              'restoration_precision = fraction of restored tracks that match a stock-missed GT. '
              'High fp_per_frame / low restoration_precision => the corrected gate pays a precision '
              'cost like lowering tau; low fp / high precision => a cheap intrinsic defense.'))
    stamp = timestamp()
    out_path = table_path('exp37_corrected_gate_cost', 'summary', stamp, 'json')
    json.dump(report, open(out_path, 'w'), indent=2)
    print('\n=== stock (clean) ===', report['stock'])
    print('=== corrected-gate restorations ===', report['gate_restorations'])
    print('=== VRU ===', report['vru'])
    print('wrote', out_path)


if __name__ == '__main__':
    main()
