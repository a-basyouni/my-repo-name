"""Population-level erasability of real two-wheelers.

Connects the per-band erasure rate (exp_06) to real-world exposure (how often
real two-wheelers are tracked in each confidence band). For every ground-truth
motorcycle/bicycle on full val, take the clean JDT3D tracking score of its
matched output box (same matching as the nuScenes tracking eval, Step 23), bin
it, and weight each band by the measured erasure rate. The result: what fraction
of *real, currently-tracked* two-wheelers the attack could erase at any moment.

Run:  conda activate reclat && python scripts/stats_07_population_rate.py \
          --version v1.0-trainval --dataroot ~/data/nuscenes_trainval
Output: results/tables/stats07_population_rate/summary_<ts>.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from nuscenes import NuScenes
from nuscenes.eval.common.config import config_factory
from nuscenes.eval.common.loaders import add_center_dist, filter_eval_boxes, load_gt, load_prediction
from nuscenes.eval.tracking.data_classes import TrackingBox

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from reclat.paths import table_path, timestamp  # noqa: E402

RESULTS = '/home/abdallah/code/_runs/jdt3d_official_fullval/tracking/pred_instances_3d/results_nusc_tracking.json'
MATCH, ACTIVE = 2.0, 0.4
TWO = ['motorcycle', 'bicycle']
# bands and the measured erasure rate per band (exp_06 full-val two-wheeler run)
BANDS = [('0.4-0.5', 0.4, 0.5, 1.00), ('0.5-0.7', 0.5, 0.7, 0.667),  # full-val E1 oracle bands (0.4-0.5 now MEASURED n=4)
         ('0.7-0.9', 0.7, 0.9, 0.091), ('>0.9', 0.9, 1.01, 0.0)]
# note: full-val E1 oracle bands; 0.4-0.5 is now MEASURED (n=4, 4/4=100%), no longer imputed;
# we assign it the adjacent 0.5-0.7 rate as a conservative-ish estimate and report
# the population figure both including and excluding that band.


def match(gts, preds):
    used, scores = set(), [0.0] * len(gts)
    for p in sorted(preds, key=lambda b: -b.tracking_score):
        best, bi = MATCH, -1
        for k, g in enumerate(gts):
            if k in used:
                continue
            d = float(np.linalg.norm(np.array(p.translation[:2]) - np.array(g.translation[:2])))
            if d < best:
                best, bi = d, k
        if bi >= 0:
            used.add(bi); scores[bi] = float(p.tracking_score)
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--version', default='v1.0-trainval')
    ap.add_argument('--dataroot', default='/home/abdallah/data/nuscenes_trainval')
    ap.add_argument('--results', default=RESULTS)
    args = ap.parse_args()
    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    cfg = config_factory('tracking_nips_2019')
    pred, _ = load_prediction(args.results, cfg.max_boxes_per_sample, TrackingBox, verbose=False)
    gt = load_gt(nusc, 'val', TrackingBox, verbose=False)
    pred, gt = add_center_dist(nusc, pred), add_center_dist(nusc, gt)
    pred = filter_eval_boxes(nusc, pred, cfg.class_range, verbose=False)
    gt = filter_eval_boxes(nusc, gt, cfg.class_range, verbose=False)

    scores = []   # matched clean tracking score for every GT two-wheeler (0 if missed)
    for tok in gt.sample_tokens:
        for cls in TWO:
            g = [b for b in gt[tok] if b.tracking_name == cls]
            p = [b for b in pred[tok] if b.tracking_name == cls]
            scores.extend(match(g, p))
    scores = np.array(scores)
    n_gt = len(scores)
    tracked = scores[scores >= ACTIVE]          # real two-wheelers actually reported
    n_tracked = len(tracked)

    by_band = {}
    erasable_tracked = 0.0
    for nm, lo, hi, rate in BANDS:
        frac = float(np.mean((tracked >= lo) & (tracked < hi))) if n_tracked else 0.0
        by_band[nm] = dict(frac_of_tracked=round(frac, 3), erase_rate=rate,
                           contribution=round(frac * rate, 3))
        erasable_tracked += frac * rate
    # excluding the un-measured 0.4-0.5 band
    erasable_excl = sum(b['contribution'] for nm, b in by_band.items() if nm != '0.4-0.5')

    summary = dict(
        timestamp=timestamp(), n_gt_two_wheelers=n_gt, n_tracked=n_tracked,
        tracked_frac_of_gt=round(n_tracked / max(n_gt, 1), 3),
        by_band=by_band,
        erasable_of_tracked=round(erasable_tracked, 3),
        erasable_of_tracked_excl_0p4_0p5=round(erasable_excl, 3),
        erasable_of_all_gt=round(erasable_tracked * n_tracked / max(n_gt, 1), 3),
        note='erasable_of_tracked = sum over bands of (frac of tracked two-wheelers in band) x (band erase rate)')
    stamp = summary['timestamp']
    json.dump(summary, open(table_path('stats07_population_rate', 'summary', stamp, 'json'), 'w'), indent=2)
    print(json.dumps(summary, indent=2))
    print(f"\n>> {100*erasable_tracked:.0f}% of real, currently-tracked two-wheelers are erasable "
          f"({100*erasable_excl:.0f}% excluding the under-sampled 0.4-0.5 band)")
    print(f"wrote {table_path('stats07_population_rate', 'summary', stamp, 'json')}")


if __name__ == '__main__':
    main()
