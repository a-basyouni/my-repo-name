"""Phase 3 (physical plausibility): are the injected decoys statistically like real nuScenes cars?

Reviewer: strengthen "physically grounded" by comparing the decoy to real HDL-32E car returns on
sensor-level statistics, not just point count. For real GT vehicles and for the ray-constrained
decoys (at the erased victims' ranges) we compute, per object: number of returned points, number of
beams (rings) hit, azimuth span, elevation span -- all as a function of range. If the decoy's
statistics fall within the real-car distribution at matched range, the simulated spoof is
sensor-level realistic. CPU only.

Run: conda activate reclat && python scripts/exp_30_decoy_realism.py \
        --version v1.0-trainval --dataroot ~/data/nuscenes_trainval
Output: results/tables/exp30_decoy_realism/{cases,summary}_<ts>.{json,csv}
        results/figures/paper_figures/decoy_realism_<ts>.{pdf,png}
"""
import argparse
import csv as _csv
import json
import sys
from pathlib import Path

import numpy as np
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.geometry_utils import points_in_box

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from reclat.data import SceneStream  # noqa: E402
from reclat.paths import figure_path, table_path, timestamp  # noqa: E402
from reclat.raycast import SensorModel, cast_box, realistic_budget  # noqa: E402

EXP = 'exp30_decoy_realism'
DET_CSV = ROOT / 'results/tables/exp06_jdt3d_optimized_attack/victims_20261120_124924.csv'  # full-150-val E1 pool
CAR = np.array([4.5, 1.9, 1.6])
MIN_PTS = 8
VEHICLE = {'vehicle.car', 'vehicle.truck'}


def stats(xyz, ring):
    rxy = np.hypot(xyz[:, 0], xyz[:, 1])
    az = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
    elev = np.degrees(np.arctan2(xyz[:, 2], rxy))
    return dict(n=len(xyz), rng=float(np.median(rxy)), n_rings=int(len(np.unique(ring))),
                az_span=float(az.max() - az.min()), elev_span=float(elev.max() - elev.min()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--version', default='v1.0-trainval')
    ap.add_argument('--dataroot', default='/home/abdallah/data/nuscenes_trainval')
    args = ap.parse_args()
    victims = [r for r in _csv.DictReader(open(DET_CSV)) if int(r['best_frames_below_active']) > 0]
    scenes = sorted({r['scene'] for r in victims})
    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    names = [s['name'] for s in nusc.scene]

    real, decoy = [], []
    sensor_ref = None
    for scene in scenes:
        stream = SceneStream(nusc, names.index(scene))
        keys = [i for i, f in enumerate(stream.frames) if f.is_key_frame]
        for i in keys[::3]:                                  # sample key frames
            cloud = stream.load(i)
            if sensor_ref is None:
                sensor_ref = SensorModel.from_sweep(cloud)
            _, boxes, _ = nusc.get_sample_data(stream.frames[i].token)
            for box in boxes:
                if nusc.get('sample_annotation', box.token)['category_name'] not in VEHICLE:
                    continue
                m = points_in_box(box, cloud[:, :3].T)
                if m.sum() < MIN_PTS:
                    continue
                s = stats(cloud[m][:, :3], cloud[m][:, 4]); s['scene'] = scene
                real.append(s)
        print(f'  {scene}: {len([r for r in real if r["scene"]==scene])} real car boxes', flush=True)

    # decoys at the erased victims' ranges (range-dependent stats; azimuth placement is immaterial)
    for r in victims:
        rng = float(r['victim_range_m']) + float(r['best_distance_m'])
        center = np.array([max(rng, 1.0), 0.0, 0.0], dtype=np.float32)
        ph = cast_box(sensor_ref, center, CAR, 0.0,
                      max_points=realistic_budget(float(np.hypot(center[0], center[1]))),
                      rng=np.random.default_rng(0))
        if len(ph) >= MIN_PTS:
            s = stats(ph[:, :3], ph[:, 4]); s['scene'] = r['scene']; decoy.append(s)

    def band(rows, key, lo, hi):
        v = [x[key] for x in rows if lo <= x['rng'] < hi]
        return v

    stamp = timestamp()
    # compare decoy vs real in the moderate-range band the victims occupy (10-35 m)
    bands = [(10, 20), (20, 35)]
    comp = {}
    for lo, hi in bands:
        comp[f'{lo}-{hi}m'] = {}
        for key in ['n', 'n_rings', 'az_span', 'elev_span']:
            rv, dv = band(real, key, lo, hi), band(decoy, key, lo, hi)
            comp[f'{lo}-{hi}m'][key] = dict(
                real_median=round(float(np.median(rv)), 2) if rv else None,
                real_iqr=[round(float(np.percentile(rv, 25)), 2), round(float(np.percentile(rv, 75)), 2)] if rv else None,
                decoy_median=round(float(np.median(dv)), 2) if dv else None, n_real=len(rv), n_decoy=len(dv))
    summary = dict(timestamp=stamp, n_real=len(real), n_decoy=len(decoy), car_box=CAR.tolist(),
                   by_range_band=comp,
                   note='Sensor-level statistics of injected decoys vs real GT vehicle returns, by '
                        'range band. If the decoy medians lie inside the real-car IQR, the decoy is '
                        'sensor-level realistic. Decoy point counts are capped at the p90 real-car '
                        'budget, so they sit at the dense end of the real distribution by design.')
    for coll, name in ((real, 'real'), (decoy, 'decoy')):
        if coll:
            with open(table_path(EXP, f'cases_{name}', stamp, 'csv'), 'w', newline='') as f:
                w = _csv.DictWriter(f, fieldnames=list(coll[0])); w.writeheader(); w.writerows(coll)
    json.dump(summary, open(table_path(EXP, 'summary', stamp, 'json'), 'w'), indent=2)
    print(json.dumps(summary, indent=2))

    # figure: points vs range and beams vs range, decoy over real
    try:
        import matplotlib.pyplot as plt
        from reclat.figstyle import PALETTE, apply, grid, save
        apply()
        fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.5))
        for ax, key, ylab in ((axes[0], 'n', r'returned points'), (axes[1], 'n_rings', r'beams (rings) hit')):
            ax.scatter([r['rng'] for r in real], [r[key] for r in real], s=6, c=PALETTE['grey'],
                       alpha=0.3, edgecolor='none', label=r'real cars', zorder=2)
            ax.scatter([d['rng'] for d in decoy], [d[key] for d in decoy], s=22, c=PALETTE['red'],
                       edgecolor='black', linewidth=0.4, label=r'decoys', zorder=3)
            ax.set_xlabel(r'Range (m)'); ax.set_ylabel(ylab); grid(ax)
            if key == 'n':
                ax.set_yscale('log')
        leg = axes[0].legend(loc='upper right', fontsize=6.5); leg.get_frame().set_linewidth(0.5)
        fig.tight_layout()
        save(fig, figure_path('paper_figures', 'decoy_realism', stamp, 'pdf'))
        print('wrote decoy_realism figure')
    except Exception as e:
        print('figure skipped:', e)
    print(f"wrote {table_path(EXP, 'summary', stamp, 'json').parent}/*_{stamp}")


if __name__ == '__main__':
    main()
