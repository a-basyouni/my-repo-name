"""How many real objects does JDT3D see with a score just above its threshold?

Reads the authors' tracking output on full nuScenes val (Step 22) and the
ground truth. Ground truth is loaded and filtered exactly as the nuScenes
tracking evaluation does (class ranges, boxes with no LiDAR/radar points
removed). Each ground-truth box is matched to at most one output box of the same
class within 2 m, highest score first (the nuScenes matching rule). Unmatched
boxes get score 0.

A track stays active while its score is above 0.4 (JDT3D's score_threshold);
below that it starts to age out. A box is "marginal" if its score is in
[0.40, 0.45): a drop of 0.05 or less makes the track go inactive.

Run:  conda activate reclat && python scripts/stats_02_marginal_objects.py
Output: results/tables/stats02_marginal_objects/{boxes,by_class,by_range,summary}_<timestamp>.{csv,json}
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from nuscenes.eval.common.config import config_factory
from nuscenes.eval.common.loaders import add_center_dist, filter_eval_boxes, load_gt, load_prediction
from nuscenes.eval.tracking.data_classes import TrackingBox
from nuscenes.nuscenes import NuScenes

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from reclat.paths import table_path, timestamp  # noqa: E402

DATAROOT = '/home/abdallah/data/nuscenes_trainval'
RESULTS = '/home/abdallah/code/_runs/jdt3d_official_fullval/tracking/pred_instances_3d/results_nusc_tracking.json'
EXP = 'stats02_marginal_objects'
ACTIVE = 0.4
MATCH = 2.0
BANDS = [('missed', 0.0, 0.2), ('below_active', 0.2, 0.4), ('marginal', 0.4, 0.45),
         ('near', 0.45, 0.5), ('confident', 0.5, 1.01)]
RANGES = [(0, 10), (10, 20), (20, 30), (30, 40), (40, 50)]


def band(s):
    if s == 0.0:
        return 'missed'
    return next(n for n, lo, hi in BANDS if lo <= s < hi)


def match(gts, preds):
    """Score of the output box matched to each ground-truth box (0 if none)."""
    scores = [0.0] * len(gts)
    if not gts:
        return scores
    g = np.array([b.translation[:2] for b in gts])
    taken = np.zeros(len(gts), bool)
    for p in sorted(preds, key=lambda b: -b.tracking_score):
        d = np.linalg.norm(g - np.array(p.translation[:2]), axis=1)
        d[taken] = np.inf
        k = int(d.argmin())
        if d[k] < MATCH:
            taken[k] = True
            scores[k] = float(p.tracking_score)
    return scores


def share(rows, name):
    return sum(r['band'] == name for r in rows) / max(len(rows), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=RESULTS)
    args = ap.parse_args()

    cfg = config_factory('tracking_nips_2019')
    nusc = NuScenes('v1.0-trainval', DATAROOT, verbose=False)
    pred, _ = load_prediction(args.results, cfg.max_boxes_per_sample, TrackingBox, verbose=False)
    gt = load_gt(nusc, 'val', TrackingBox, verbose=False)
    pred, gt = add_center_dist(nusc, pred), add_center_dist(nusc, gt)
    pred = filter_eval_boxes(nusc, pred, cfg.class_range, verbose=False)
    gt = filter_eval_boxes(nusc, gt, cfg.class_range, verbose=False)

    rows = []
    for tok in gt.sample_tokens:
        for cls in cfg.tracking_names:
            g = [b for b in gt[tok] if b.tracking_name == cls]
            p = [b for b in pred[tok] if b.tracking_name == cls]
            for b, s in zip(g, match(g, p)):
                rows.append(dict(sample=tok, instance=b.tracking_id, cls=cls, range_m=round(b.ego_dist, 2),
                                 lidar_pts=b.num_pts, score=round(s, 4), band=band(s)))

    stamp = timestamp()
    with open(table_path(EXP, 'boxes', stamp, 'csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def stats(sub):
        inst = defaultdict(list)
        for r in sub:
            inst[r['instance']].append(r)
        tracked = [v for v in inst.values() if any(r['score'] >= ACTIVE for r in v)]
        return dict(boxes=len(sub), **{f'share_{n}': round(share(sub, n), 4) for n, _, _ in BANDS},
                    instances=len(inst), instances_tracked=len(tracked),
                    # of objects that are tracked at some point, how many spend a frame in the marginal band
                    share_tracked_instances_ever_marginal=round(
                        sum(any(r['band'] == 'marginal' for r in v) for v in tracked) / max(len(tracked), 1), 4),
                    median_marginal_frames_per_tracked_instance=float(np.median(
                        [sum(r['band'] == 'marginal' for r in v) for v in tracked])) if tracked else None)

    by_class = [dict(cls=c, **stats([r for r in rows if r['cls'] == c])) for c in cfg.tracking_names]
    by_class.append(dict(cls='all', **stats(rows)))
    by_range = [dict(cls=c, range_m=f'{lo}-{hi}', **stats([r for r in rows if (c == 'all' or r['cls'] == c)
                                                           and lo <= r['range_m'] < hi]))
                for c in list(cfg.tracking_names) + ['all'] for lo, hi in RANGES]
    by_range = [r for r in by_range if r['boxes']]
    for name, tab in (('by_class', by_class), ('by_range', by_range)):
        with open(table_path(EXP, name, stamp, 'csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(tab[0]))
            w.writeheader()
            w.writerows(tab)
    json.dump(dict(timestamp=stamp, results=args.results, active_threshold=ACTIVE, match_m=MATCH,
                   bands={n: [lo, hi] for n, lo, hi in BANDS}, by_class=by_class),
              open(table_path(EXP, 'summary', stamp, 'json'), 'w'), indent=2)

    print(f'{"class":<11}{"boxes":>8}{"missed":>8}{"0.2-0.4":>8}{"marg.":>8}{"0.45-.5":>8}{"conf.":>8}'
          f'{"tracked":>9}{"ever marg.":>11}')
    for r in by_class:
        print(f'{r["cls"]:<11}{r["boxes"]:>8}' + ''.join(f'{100 * r["share_" + n]:>7.1f}%' for n, _, _ in BANDS)
              + f'{r["instances_tracked"]:>9}{100 * r["share_tracked_instances_ever_marginal"]:>10.1f}%')
    print(f'wrote {table_path(EXP, "summary", stamp, "json").parent}/*_{stamp}')


if __name__ == '__main__':
    main()
