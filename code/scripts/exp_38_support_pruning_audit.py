"""exp_38 -- Does the support-pruning defense share the stale-fields bug?

_drop_unsupported drops coasting queries with < support_min_pts LiDAR points within support_radius
of their box centre, reading ti.bboxes -- stale for suppressed queries (same pattern as exp_36).
We test on the 18 attacked victims whether the victim is erased under:
  none              : no defense (reproduces the attack)
  support_stock     : _drop_unsupported reading ti.bboxes       (as shipped)
  support_corrected : _drop_unsupported reading ti.cache_bboxes (current decode)
If support_corrected still leaves the victim erased, the paper's "support-pruning is ineffective"
result is robust to the bug (expected: the victim's query sits on the real victim, which has points,
so it passes the support test at either position; and even dropping it cannot recover the victim
because the fresh route is too weak -- exp_36).
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from exp_06_jdt3d_optimized_attack import ACTIVE, find  # noqa: E402
from exp_36_consistency_gate_audit import (AUDIT, AUDIT_RUN, ATTACK_KEY, K, AFTER,  # noqa: E402
                                           build_placements, stable_rng, inject)
from reclat.data import SceneStream, assemble  # noqa: E402
from reclat.jdt3d import JDT3DTracker  # noqa: E402
from reclat.paths import table_path, timestamp  # noqa: E402

SP_RADIUS, SP_MIN = 2.0, 3


def main():
    import csv as _csv
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenes', nargs='+',
                    default=open('/tmp/claude-1001/-home-abdallah-Documents-UA-Work-Research-Usinex/'
                                 'ce814af1-7496-4c07-9559-63893c4d270f/scratchpad/erased_scenes.txt').read().split())
    ap.add_argument('--version', default='v1.0-trainval')
    ap.add_argument('--dataroot', default='/home/abdallah/data/nuscenes_trainval')
    args = ap.parse_args()

    audit = {(r['scene'], r['victim']): r for r in
             _csv.DictReader(open(ROOT / 'results/tables' / AUDIT / f'victims_{AUDIT_RUN}.csv'))
             if int(r['sel_erased']) > 0}
    from nuscenes.nuscenes import NuScenes
    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    names = [s['name'] for s in nusc.scene]
    trk = JDT3DTracker(support_radius=SP_RADIUS, support_min_pts=SP_MIN)

    # patched _drop_unsupported with a switchable position source + a counter for victim drop
    def patched_drop(points):
        ti = trk.rt.track_instances
        if ti is None or len(ti) == 0:
            return
        coasting = ti.disappear_time > 0
        if not bool(coasting.any()):
            return
        src = getattr(trk, '_sp_src', 'bboxes')
        ct = (ti.cache_bboxes if (src == 'cache' and hasattr(ti, 'cache_bboxes')) else ti.bboxes)
        centres = ct[:, :2].detach().cpu().numpy()
        obj = ti.obj_idxes.detach().cpu().numpy()
        pxy = points[:, :2]
        keep = np.ones(len(ti), dtype=bool)
        for k in range(len(ti)):
            if bool(coasting[k]):
                npts = int((((pxy - centres[k]) ** 2).sum(1) < trk.support_radius ** 2).sum())
                if npts < trk.support_min_pts:
                    keep[k] = False
                    if int(obj[k]) == getattr(trk, '_dbg_vobj', -999):
                        trk._victim_dropped = True
        if not keep.all():
            trk.rt.track_instances = ti[torch.from_numpy(keep).to(ti.obj_idxes.device)]
    trk._drop_unsupported = patched_drop

    rows = []
    for scene in args.scenes:
        kv = [k for k in audit if k[0] == scene]
        if not kv:
            continue
        v = max((audit[k] for k in kv), key=lambda r: int(r['sel_frames']))
        vid, best_pidx, vobj = v['victim'], int(v['best_pidx']), int(v['victim'].split('-')[1])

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

        trk.support_radius = 0.0            # gate off for the clean pass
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
        trk.support_radius = 0.0
        trk.set_state(before[dirty[0]])
        for i in dirty:
            step(atk, i, False)
        s_corrupt = trk.get_state()

        trk._dbg_vobj = vobj
        for cfg, rad, src in [('none', 0.0, 'bboxes'), ('support_stock', SP_RADIUS, 'bboxes'),
                              ('support_corrected', SP_RADIUS, 'cache')]:
            trk.set_state(s_corrupt)
            trk.support_radius = rad
            trk._sp_src = src
            trk._victim_dropped = False
            for i in follow:
                if i not in vbox:
                    continue
                out = step(clouds, i, True)
                j = find(out, vbox[i], vlabel)
                os_ = float(out.scores[j]) if j >= 0 else 0.0
                rows.append(dict(scene=scene, victim=vid, frame=i, cfg=cfg,
                                 erased=int(os_ < ACTIVE), victim_dropped=int(trk._victim_dropped)))
        print(f"  {scene} {vid}: done", flush=True)

    none_er = {(r['scene'], r['frame']) for r in rows if r['cfg'] == 'none' and r['erased'] == 1}
    agg = {}
    for cfg in ('none', 'support_stock', 'support_corrected'):
        rs = [r for r in rows if r['cfg'] == cfg and (r['scene'], r['frame']) in none_er]
        agg[cfg] = dict(n=len(rs),
                        still_erased_frac=round(float(np.mean([r['erased'] for r in rs])), 3) if rs else None,
                        victim_dropped_frac=round(float(np.mean([r['victim_dropped'] for r in rs])), 3) if rs else None)
    stamp = timestamp()
    out_path = table_path('exp38_support_pruning_audit', 'summary', stamp, 'json')
    json.dump(dict(timestamp=stamp, support_radius=SP_RADIUS, support_min_pts=SP_MIN,
                   over_attack_erased=agg, rows=rows,
                   note=('still_erased_frac over frames erased with no defense; victim_dropped_frac = '
                         'did support-pruning drop the victim query. If support_corrected still ~1.0 '
                         'erased, the paper\'s "support-pruning ineffective" result is robust to the '
                         'stale-fields bug.')), open(out_path, 'w'), indent=2)
    print('\n=== support-pruning over attack-erased frames ===')
    for cfg in ('none', 'support_stock', 'support_corrected'):
        print(f"  {cfg:18s}: still_erased={agg[cfg]['still_erased_frac']}  victim_dropped={agg[cfg]['victim_dropped_frac']}  n={agg[cfg]['n']}")
    print('wrote', out_path)


if __name__ == '__main__':
    main()
