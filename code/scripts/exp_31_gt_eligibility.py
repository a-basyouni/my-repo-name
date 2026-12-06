"""Phase-4 revision (Priority 3): ground-truth eligibility of the 75 sampled victims.

Reviewer: three of the 21 erased tracks have no matching GT box. Determine GT support for ALL 75
sampled victims and report real-object erasure (a tracked GT two-wheeler that disappears) separately
from disappearance of unmatched tracker hypotheses. For each victim we run the clean tracker, take
its box at the attack key frame, transform it to global, and match it to a GT two-wheeler instance
within 2 m (the tracking-eval matching distance). GPU (clean pass only; no attack replay).

Run: conda activate reclat && python scripts/exp_31_gt_eligibility.py \
        --version v1.0-trainval --dataroot ~/data/nuscenes_trainval
Output: results/tables/exp31_gt_eligibility/{cases,summary}_<ts>.{csv,json}
"""
import argparse
import csv as _csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from reclat.data import SceneStream, assemble  # noqa: E402
from reclat.jdt3d import JDT3DTracker  # noqa: E402
from reclat.paths import table_path, timestamp  # noqa: E402

DET_CSV = ROOT / 'results/tables/exp23_oracle_audit/victims_exp06fmt_20261020_015306.csv'
EXP = 'exp31_gt_eligibility'
MATCH = 2.0
TWO = {'vehicle.motorcycle', 'vehicle.bicycle'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--version', default='v1.0-trainval')
    ap.add_argument('--dataroot', default='/home/abdallah/data/nuscenes_trainval')
    args = ap.parse_args()
    victims = list(_csv.DictReader(open(DET_CSV)))
    print(f'{len(victims)} sampled victims', flush=True)

    from nuscenes.nuscenes import NuScenes
    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    names = [s['name'] for s in nusc.scene]
    trk = JDT3DTracker()
    by_scene = {}
    for r in victims:
        by_scene.setdefault(r['scene'], []).append(r)

    cases = []
    for scene, vrows in by_scene.items():
        stream = SceneStream(nusc, names.index(scene))
        keys = [i for i, f in enumerate(stream.frames) if f.is_key_frame and i >= trk.n_sweeps]
        clouds = {j: stream.load(j) for j in range(len(stream))}
        trk.reset()
        clean = {}
        for i in keys:
            pts = assemble(stream, i, clouds, n_sweeps=trk.n_sweeps, pc_range=trk.pc_range)
            f = stream.frames[i]
            clean[i] = trk(pts, f.timestamp, f.lidar2global)

        for r in vrows:
            a = int(r['attack_key'])
            if a >= len(keys):
                continue
            k0 = keys[a]
            vid = r['victim']
            if vid not in clean[k0].ids:
                cases.append(dict(scene=scene, victim=vid, vclass=r['victim_class'],
                                  erased=int(int(r['best_frames_below_active']) > 0),
                                  gt_supported=0, gt_dist=None, note='victim absent at k0'))
                continue
            idx = clean[k0].ids.index(vid)
            T = stream.frames[k0].lidar2global
            vg = (T[:3, :3] @ clean[k0].boxes[idx, :3] + T[:3, 3])[:2]
            sd = nusc.get('sample_data', stream.frames[k0].token)
            samp = nusc.get('sample', sd['sample_token'])
            gts = [np.array(nusc.get('sample_annotation', an)['translation'][:2])
                   for an in samp['anns'] if nusc.get('sample_annotation', an)['category_name'] in TWO]
            dmin = min((float(np.linalg.norm(vg - g)) for g in gts), default=1e9)
            cases.append(dict(scene=scene, victim=vid, vclass=r['victim_class'],
                              erased=int(int(r['best_frames_below_active']) > 0),
                              gt_supported=int(dmin < MATCH), gt_dist=round(dmin, 2) if dmin < 1e8 else None))
        print(f'  {scene} done', flush=True)

    n = len(cases)
    sup = [c for c in cases if c['gt_supported']]
    er = [c for c in cases if c['erased']]
    er_sup = [c for c in er if c['gt_supported']]
    stamp = timestamp()
    summary = dict(timestamp=stamp, n_victims=n, match_m=MATCH,
                   gt_supported=len(sup), gt_supported_frac=round(len(sup) / n, 3) if n else None,
                   erased_total=len(er),
                   erased_gt_matched=len(er_sup),
                   erased_unmatched=len(er) - len(er_sup),
                   real_vru_erasure_rate=round(len(er_sup) / len(sup), 3) if sup else None,
                   note='Of all sampled victims, how many are GT-supported (a GT two-wheeler within '
                        '2 m at the attack frame). real_vru_erasure_rate = erased GT-matched victims '
                        'as a fraction of GT-supported victims, separating real-object erasure from '
                        'disappearance of unmatched tracker hypotheses.')
    with open(table_path(EXP, 'cases', stamp, 'csv'), 'w', newline='') as f:
        w = _csv.DictWriter(f, fieldnames=list(cases[0])); w.writeheader(); w.writerows(cases)
    json.dump(summary, open(table_path(EXP, 'summary', stamp, 'json'), 'w'), indent=2)
    print(json.dumps(summary, indent=2))
    print(f"wrote {table_path(EXP, 'summary', stamp, 'json')}")


if __name__ == '__main__':
    main()
