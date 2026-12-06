"""exp_51 -- fresh-route intervention (Phase 2, mechanism causality).

Tests the deferred claim (discussion.tex): a targeted intervention that selectively strengthens the
FRESH (newborn) proposal route recovers the erased victim, or it does not. S7 measures that the newborn
query at the victim is weak (median 0.16, below tau=0.4); here we ask, causally, at what fresh-only
threshold tau_f the victim becomes recoverable through the fresh route ALONE, and what that same tau_f
costs in newborn false positives on clean validation. The fresh route is independent of the carried
query, so if it could report the victim it would be an attack-robust intrinsic fix.

Two parts:
  --analyze : read exp_25_postdecoder_probe output (newborn score per erased victim-frame) and compute
              the recovery-vs-tau_f curve. CPU only.
  --fp-pass : clean-val newborn two-wheeler detections in [tau_f, 0.4) per key frame, with GT phantom
              fraction (nuScenes GT two-wheelers, global frame). GPU. The price of the intervention,
              comparable to the carried-route consistency-restore cost in S8.1.

Run (after the exp_25 probe over all 25 erased-victim scenes has finished):
  conda activate reclat && python scripts/exp_51_freshroute_intervention.py --analyze
  conda activate reclat && python scripts/exp_51_freshroute_intervention.py --fp-pass --all-val \
        --version v1.0-trainval --dataroot ~/data/nuscenes_trainval
Output: results/tables/exp51_freshroute_intervention/{recovery,fp,summary}_<ts>.{csv,json}
"""
import argparse
import csv
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from reclat.paths import table_path, timestamp  # noqa: E402

EXP = 'exp51_freshroute_intervention'
ACTIVE = 0.4
TAU_F = [0.40, 0.35, 0.30, 0.25, 0.20, 0.16, 0.12]
NEAR = 2.0
GT_TWO = {'vehicle.motorcycle', 'vehicle.bicycle'}


def rel_xy(T_l2g, p_global):
    """Global point -> the current LiDAR/ego frame, the frame the decoder bboxes live in."""
    Ti = np.linalg.inv(T_l2g)
    q = Ti[:3, :3] @ np.asarray(p_global, dtype=float) + Ti[:3, 3]
    return q[:2]


# ----------------------------------------------------------------- Part A: recovery curve
def latest_probe():
    files = sorted(glob.glob(str(ROOT / 'results/tables/exp25_postdecoder_probe/summary_*.json')))
    return files[-1] if files else None


def analyze(probe_json):
    d = json.load(open(probe_json))
    rows = [r for r in d['rows'] if r.get('erased') and r.get('newborn_vru') is not None]
    # one victim per scene in the probe set
    by_victim = defaultdict(list)
    for r in rows:
        by_victim[r['scene']].append(float(r['newborn_vru']))
    carried = [float(r['carried_vru']) for r in d['rows']
               if r.get('erased') and r.get('carried_vru') is not None]
    newborn = [float(r['newborn_vru']) for r in rows]
    out = []
    n_frames, n_victims = len(newborn), len(by_victim)
    for tf in TAU_F:
        fr = sum(1 for s in newborn if s >= tf)
        vic_any = sum(1 for s in by_victim.values() if any(x >= tf for x in s))
        vic_all = sum(1 for s in by_victim.values() if all(x >= tf for x in s))
        out.append(dict(tau_f=tf, frames_recovered=fr, frames_total=n_frames,
                        frame_recovery=round(fr / n_frames, 3) if n_frames else None,
                        victims_any=vic_any, victims_all=vic_all, victims_total=n_victims))
    stats = dict(probe=Path(probe_json).name, n_erased_frames=n_frames, n_victims=n_victims,
                 newborn_median=round(float(np.median(newborn)), 3),
                 newborn_p90=round(float(np.percentile(newborn, 90)), 3),
                 newborn_max=round(float(np.max(newborn)), 3),
                 carried_median=round(float(np.median(carried)), 3) if carried else None)
    return out, stats


# ----------------------------------------------------------------- Part B: clean-val FP cost
def fp_pass(args):
    from nuscenes.nuscenes import NuScenes
    from reclat.data import SceneStream, assemble
    from reclat.jdt3d import TRACK_CLASSES, JDT3DTracker
    two_idx = [i for i, c in enumerate(TRACK_CLASSES) if c in ('motorcycle', 'bicycle')]

    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    names = [s['name'] for s in nusc.scene]
    if args.all_val:
        from nuscenes.utils.splits import val
        scenes = [s for s in val if s in names]
    else:
        scenes = [s['name'] for s in nusc.scene][:args.max_scenes]
    trk = JDT3DTracker()

    stash = {}
    orig_fs = trk.model.frame_summarization

    def wrapped_fs(ti, tracking=True):
        try:
            logits = ti.cache_logits if hasattr(ti, 'cache_logits') else ti.logits
            bboxes = ti.cache_bboxes if hasattr(ti, 'cache_bboxes') else ti.bboxes
            sc = logits[:, :len(TRACK_CLASSES)].sigmoid().detach().cpu().numpy()
            stash['two'] = sc[:, two_idx].max(1)                 # best two-wheeler class score per query
            stash['xy'] = bboxes[:, :2].detach().cpu().numpy()
            stash['newborn'] = (~ti.track_query_mask.detach().cpu().numpy().astype(bool)
                                if hasattr(ti, 'track_query_mask') else np.ones(len(sc), bool))
        except Exception as e:
            stash['err'] = str(e)
        return orig_fs(ti, tracking)
    trk.model.frame_summarization = wrapped_fs

    add = {tf: 0 for tf in TAU_F}          # newborn two-wheeler dets in [tau_f, 0.4), deduped vs reports
    phantom = {tf: 0 for tf in TAU_F}
    nframes = 0
    for si, scene in enumerate(scenes):
        stream = SceneStream(nusc, names.index(scene))
        keys = [i for i, f in enumerate(stream.frames) if f.is_key_frame and i >= trk.n_sweeps]
        clouds = {j: stream.load(j) for j in range(len(stream))}
        trk.reset()
        for i in keys:
            pts = assemble(stream, i, clouds, n_sweeps=trk.n_sweeps, pc_range=trk.pc_range)
            f = stream.frames[i]
            out = trk(pts, f.timestamp, f.lidar2global)
            nframes += 1
            if 'xy' not in stash:
                continue
            # already-reported two-wheeler boxes (global), to dedup the "added" detections
            rep = np.array([b[:2] for b, l, s in zip(out.boxes, out.labels, out.scores)
                            if int(l) in two_idx and float(s) >= ACTIVE], dtype=float).reshape(-1, 2)
            # GT two-wheelers this key frame, transformed into the decoder's LiDAR/ego frame
            sd = nusc.get('sample_data', stream.frames[i].token)
            samp = nusc.get('sample', sd['sample_token'])
            gt = np.array([rel_xy(f.lidar2global, nusc.get('sample_annotation', a)['translation'])
                           for a in samp['anns']
                           if nusc.get('sample_annotation', a)['category_name'] in GT_TWO],
                          dtype=float).reshape(-1, 2)
            nb = stash['newborn']
            for q in np.where(nb)[0]:
                s = float(stash['two'][q])
                if s >= ACTIVE:
                    continue                                     # already reportable, not "added"
                xy = stash['xy'][q]
                if rep.size and np.min(np.hypot(rep[:, 0] - xy[0], rep[:, 1] - xy[1])) < NEAR:
                    continue                                     # duplicate of an existing report
                matched = bool(gt.size and
                               np.min(np.hypot(gt[:, 0] - xy[0], gt[:, 1] - xy[1])) < NEAR)
                for tf in TAU_F:
                    if s >= tf:
                        add[tf] += 1
                        if not matched:
                            phantom[tf] += 1
        print(f"  [{si+1}/{len(scenes)}] {scene} cumulative frames={nframes}", flush=True)

    rows = []
    for tf in TAU_F:
        a = add[tf]
        rows.append(dict(tau_f=tf, added_per_frame=round(a / nframes, 3) if nframes else None,
                         added_total=a, phantom=phantom[tf],
                         phantom_frac=round(phantom[tf] / a, 3) if a else None))
    return rows, dict(n_scenes=len(scenes), n_key_frames=nframes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--analyze', action='store_true')
    ap.add_argument('--fp-pass', action='store_true')
    ap.add_argument('--probe', default=None, help='exp_25 summary json (default: latest)')
    ap.add_argument('--version', default='v1.0-trainval')
    ap.add_argument('--dataroot', default='/home/abdallah/data/nuscenes_trainval')
    ap.add_argument('--all-val', action='store_true')
    ap.add_argument('--max-scenes', type=int, default=20)
    args = ap.parse_args()
    if not (args.analyze or args.fp_pass):
        args.analyze = True

    stamp = timestamp()
    summ = dict(timestamp=stamp, tau_f_sweep=TAU_F, active=ACTIVE)

    if args.analyze:
        pj = args.probe or latest_probe()
        rec, stats = analyze(pj)
        summ['recovery'] = rec
        summ['recovery_stats'] = stats
        with open(table_path(EXP, 'recovery', stamp, 'csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rec[0].keys())); w.writeheader(); w.writerows(rec)
        print('RECOVERY (fresh route alone):'); print(json.dumps(stats, indent=2))
        for r in rec:
            print(f"  tau_f={r['tau_f']:.2f}  frames {r['frames_recovered']}/{r['frames_total']} "
                  f"({r['frame_recovery']})  victims_any={r['victims_any']}/{r['victims_total']} "
                  f"victims_all={r['victims_all']}")

    if args.fp_pass:
        fp, meta = fp_pass(args)
        summ['fp'] = fp
        summ['fp_meta'] = meta
        with open(table_path(EXP, 'fp', stamp, 'csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(fp[0].keys())); w.writeheader(); w.writerows(fp)
        print(f"\nFP COST (clean val, {meta['n_scenes']} scenes, {meta['n_key_frames']} key frames):")
        for r in fp:
            print(f"  tau_f={r['tau_f']:.2f}  added_newborn_2w/frame={r['added_per_frame']}  "
                  f"phantom_frac={r['phantom_frac']}")

    json.dump(summ, open(table_path(EXP, 'summary', stamp, 'json'), 'w'), indent=2)
    print(f"\nwrote {table_path(EXP, 'summary', stamp, 'json')}")


if __name__ == '__main__':
    main()
