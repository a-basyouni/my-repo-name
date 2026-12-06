"""Decisive probe: does JDT3D's fresh (newborn) query clear tau at the erased victim?

The intrinsic-fix question. Each frame JDT3D runs fresh detection (newborn) queries and
carried track queries through the SAME decoder, then frame_summarization filters at tau=0.4.
A victim is erased when nothing near it clears 0.4. We hook frame_summarization to read the
per-query POST-DECODER scores BEFORE filtering, and ask, on each erased clean follow frame:

  - carried-query score at the victim  (the hijacked one; expected < 0.4 -> why it is erased)
  - newborn-query score at the victim  (the fresh, independent detection)

If the newborn clears 0.4 but the victim is still erased, an intrinsic override is viable
(just stop the corrupted carried query suppressing it). If the newborn stays below 0.4, the
fresh detection itself fails -> only redundancy / another sensor recovers it. GPU.

Run: conda activate reclat && python scripts/exp_25_postdecoder_probe.py \
        --scenes scene-0100 scene-0553 scene-0916 --version v1.0-trainval --dataroot ~/data/nuscenes_trainval
"""
import argparse
import csv as _csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from exp_06_jdt3d_optimized_attack import ACTIVE, CAR, find  # noqa: E402
from reclat.data import SceneStream, assemble  # noqa: E402
from reclat.jdt3d import TRACK_CLASSES, JDT3DTracker  # noqa: E402
from reclat.paths import table_path, timestamp  # noqa: E402
from reclat.raycast import SensorModel, cast_box, occlude, realistic_budget  # noqa: E402

AUDIT, AUDIT_RUN = 'exp23_oracle_audit', '20261125_022215'  # full-150-val audit (83 victims, 28 erased)
K, AFTER, ATTACK_KEY = 10, 6, 16
DISTANCES, ANGLES, YAWS = (0.0, 1.5, 3.0), 6, 3
NEAR = 2.0            # m: a query this close to the victim counts as "at the victim"


def build_placements():
    out = []
    for dist in DISTANCES:
        bearings = [0.0] if dist == 0 else [2 * np.pi * n / ANGLES for n in range(ANGLES)]
        for ang in bearings:
            for yn in range(YAWS):
                out.append((dist, ang, np.pi * yn / YAWS))
    return out


def stable_rng(*parts):
    h = hashlib.sha256('|'.join(str(p) for p in parts).encode()).hexdigest()
    return np.random.default_rng(int(h[:16], 16))


def inject(stream, clouds, center_a, yaw_a, anchor, attacked, rng):
    out = dict(clouds)
    budget = realistic_budget(float(np.hypot(center_a[0], center_a[1])))
    for j in clouds:
        if j not in attacked:
            continue
        T = stream.transform(anchor, j)
        cj = (T[:3, :3] @ center_a + T[:3, 3]).astype(np.float32)
        dyaw = np.arctan2(T[1, 0], T[0, 0])
        sensor = SensorModel.from_sweep(clouds[j])
        ph = cast_box(sensor, cj, CAR, yaw_a + dyaw, max_points=budget, rng=rng)
        out[j] = occlude(np.concatenate([clouds[j], ph]), ph, sensor.az_step)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenes', nargs='+', default=['scene-0100', 'scene-0553', 'scene-0916'])
    ap.add_argument('--version', default='v1.0-trainval')
    ap.add_argument('--dataroot', default='/home/abdallah/data/nuscenes_trainval')
    args = ap.parse_args()

    audit = {(r['scene'], r['victim']): r for r in
             _csv.DictReader(open(ROOT / 'results/tables' / AUDIT / f'victims_{AUDIT_RUN}.csv'))
             if int(r['sel_erased']) > 0}

    from nuscenes.nuscenes import NuScenes
    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    names = [s['name'] for s in nusc.scene]
    trk = JDT3DTracker()

    # hook frame_summarization to stash per-query POST-DECODER scores before the tau filter
    stash = {}
    orig_fs = trk.model.frame_summarization

    def wrapped_fs(ti, tracking=True):
        try:
            # BUGFIX: in inference, frame_summarization fills ti.logits/ti.bboxes only for
            # above-threshold (active) queries; the real post-decoder values for EVERY query
            # (incl. the below-threshold erased/hijacked victim) live in the cache_* fields.
            # Reading ti.logits gave logit 0 -> sigmoid 0.5 and stale positions for inactive queries.
            logits = ti.cache_logits if hasattr(ti, 'cache_logits') else ti.logits
            bboxes = ti.cache_bboxes if hasattr(ti, 'cache_bboxes') else ti.bboxes
            sc = logits[:, :len(TRACK_CLASSES)].sigmoid().detach().cpu().numpy()   # (N, C)
            stash['cls_scores'] = sc
            stash['score'] = (ti.cache_scores.detach().cpu().numpy()
                              if hasattr(ti, 'cache_scores') else sc.max(1))
            stash['label'] = sc.argmax(1)
            stash['xy'] = bboxes[:, :2].detach().cpu().numpy()
            stash['newborn'] = (~ti.track_query_mask.detach().cpu().numpy().astype(bool)
                                if hasattr(ti, 'track_query_mask') else np.ones(len(ti), bool))
        except Exception as e:
            stash['err'] = str(e)
        return orig_fs(ti, tracking)
    trk.model.frame_summarization = wrapped_fs

    out_rows, summary_scenes = [], []
    for scene in args.scenes:
        key_v = [k for k in audit if k[0] == scene]
        if not key_v:
            continue
        v = max((audit[k] for k in key_v), key=lambda r: int(r['sel_frames']))
        vid, best_pidx = v['victim'], int(v['best_pidx'])
        vcls = v['vclass']; vci = TRACK_CLASSES.index(vcls)

        stream = SceneStream(nusc, names.index(scene))
        keys = [i for i, f in enumerate(stream.frames) if f.is_key_frame and i >= trk.n_sweeps]
        clouds = {j: stream.load(j) for j in range(len(stream))}
        cache = {}

        def step(cl, i, clean_input):
            if clean_input:
                if i not in cache:
                    cache[i] = assemble(stream, i, clouds, n_sweeps=trk.n_sweeps, pc_range=trk.pc_range)
                pts = cache[i]
            else:
                pts = assemble(stream, i, cl, n_sweeps=trk.n_sweeps, pc_range=trk.pc_range)
            f = stream.frames[i]
            return trk(pts, f.timestamp, f.lidar2global)

        trk.reset()
        before, clean = {}, {}
        for i in keys:
            before[i] = trk.get_state()
            clean[i] = step(clouds, i, True)
        a = ATTACK_KEY; k0 = keys[a]
        if a + 2 + AFTER >= len(keys) or vid not in clean[k0].ids:
            continue
        attacked = range(k0 - K, k0)
        dirty = [i for i in keys if any(j in attacked for j in range(i - trk.n_sweeps, i + 1))]
        follow = [i for i in keys if i > dirty[-1]][:AFTER]
        vbox = {i: clean[i].boxes[clean[i].ids.index(vid)] for i in [k0] + follow if vid in clean[i].ids}
        vlabel = int(clean[k0].labels[clean[k0].ids.index(vid)])

        bd, ba, byaw = build_placements()[best_pidx]
        center = (vbox[k0][:3] + np.array([bd * np.cos(ba), bd * np.sin(ba), 0.0])).astype(np.float32)
        rng = stable_rng(0, scene, vid, best_pidx)
        atk = inject(stream, clouds, center, byaw, k0, attacked, rng)
        trk.set_state(before[dirty[0]])
        for i in dirty:
            step(atk, i, False)

        def near_scores(vx, vy):
            if 'xy' not in stash:
                return None
            d = np.hypot(stash['xy'][:, 0] - vx, stash['xy'][:, 1] - vy)
            m = d < NEAR
            nb, cr = m & stash['newborn'], m & ~stash['newborn']
            vc = stash['cls_scores'][:, vci]
            f = lambda sel, s: round(float(s[sel].max()), 3) if bool(sel.any()) else None
            return dict(newborn_any=f(nb, stash['score']), newborn_vru=f(nb, vc),
                        carried_any=f(cr, stash['score']), carried_vru=f(cr, vc),
                        n_newborn_near=int(nb.sum()), n_carried_near=int(cr.sum()))

        erased_rows = []
        for i in follow:
            if i not in vbox:
                continue
            out = step(clouds, i, True)      # clean input, corrupted state
            j = find(out, vbox[i], vlabel)
            os_ = float(out.scores[j]) if j >= 0 else 0.0
            ns = near_scores(float(vbox[i][0]), float(vbox[i][1]))
            row = dict(scene=scene, frame=i, erased=int(os_ < ACTIVE), out_score=round(os_, 3), **(ns or {}))
            out_rows.append(row)
            if row['erased']:
                erased_rows.append(row)
            print(f"  {scene} f{i} erased={row['erased']} out={os_:.2f} | "
                  f"newborn_vru={row.get('newborn_vru')} carried_vru={row.get('carried_vru')}", flush=True)

        if erased_rows:
            nb = [r['newborn_vru'] for r in erased_rows if r['newborn_vru'] is not None]
            summary_scenes.append(dict(scene=scene, victim=vid, vclass=vcls, n_erased=len(erased_rows),
                                       newborn_vru_max=max(nb) if nb else None,
                                       newborn_clears_tau=int(any((x or 0) >= ACTIVE for x in nb))))

    stamp = timestamp()
    summ = dict(timestamp=stamp, tau=ACTIVE, scenes=summary_scenes, rows=out_rows,
                note='On erased follow frames: does a fresh NEWBORN query near the victim clear tau? '
                     'newborn_vru = best fresh-query score for the victim class within 2 m. If >= tau '
                     'while the victim is erased -> intrinsic override viable; if < tau -> fresh detection fails.')
    json.dump(summ, open(table_path('exp25_postdecoder_probe', 'summary', stamp, 'json'), 'w'), indent=2)
    print('\n' + json.dumps(summary_scenes, indent=2))
    print(f"wrote {table_path('exp25_postdecoder_probe', 'summary', stamp, 'json')}")


if __name__ == '__main__':
    main()
