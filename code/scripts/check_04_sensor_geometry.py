"""Inspect the LIDAR_TOP ray geometry so the ray-constrained phantom can match it.

Prints, from a few real sweeps: number of beams (rings), each beam's elevation
and firing count, the azimuth step within a beam, and the point density a real
car-sized box would receive at several ranges. No model, no GPU.

Run:  conda activate reclat && python scripts/check_04_sensor_geometry.py
"""
import sys
from pathlib import Path

import numpy as np
from nuscenes.nuscenes import NuScenes

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from reclat.data import SceneStream  # noqa: E402

DATAROOT = '/home/abdallah/data/nuscenes'


def main():
    nusc = NuScenes('v1.0-mini', DATAROOT, verbose=False)
    stream = SceneStream(nusc, 0)
    pts = stream.load(60)
    print(f'sweep: {len(pts)} points, columns x y z intensity ring')
    rings = pts[:, 4].astype(int)
    uniq = np.unique(rings)
    print(f'rings present: {uniq.min()}..{uniq.max()} ({len(uniq)} beams)')

    r_xy = np.hypot(pts[:, 0], pts[:, 1])
    elev = np.degrees(np.arctan2(pts[:, 2], r_xy))
    az = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
    print(f'{"ring":>4} {"elev(deg)":>10} {"count":>7} {"az step(deg)":>13} {"intens p50":>11}')
    for r in uniq:
        m = rings == r
        a = np.sort(az[m])
        steps = np.diff(a)
        steps = steps[(steps > 0) & (steps < 5)]
        print(f'{r:>4} {np.median(elev[m]):>10.3f} {m.sum():>7} '
              f'{np.median(steps) if len(steps) else float("nan"):>13.4f} '
              f'{np.median(pts[m, 3]):>11.1f}')

    print('\nintensity: min %.1f p50 %.1f p99 %.1f max %.1f'
          % (pts[:, 3].min(), np.median(pts[:, 3]), np.percentile(pts[:, 3], 99), pts[:, 3].max()))

    # how many returns a 4.5 x 1.9 x 1.6 m box would get at each range, rough:
    # vertical beams spanning the box height, azimuth samples across its width.
    print('\nrough car-box (4.5x1.9x1.6 m) returns vs range, front face only:')
    beam_elev = np.array([np.median(elev[rings == r]) for r in uniq])
    for rng in (8, 12, 20, 30, 40):
        half_w = np.degrees(np.arctan2(0.95, rng))         # half width angular
        top = np.degrees(np.arctan2(1.6 - 1.8, rng))       # box top rel sensor at 1.8 m height
        bot = np.degrees(np.arctan2(0.0 - 1.8, rng))
        n_beams = int(((beam_elev >= min(top, bot)) & (beam_elev <= max(top, bot))).sum())
        az_step = 0.2  # typical from the table
        n_az = int(2 * half_w / az_step)
        print(f'  {rng:>3} m: ~{n_beams} beams x ~{n_az} az = ~{n_beams * n_az} points on the near face')


if __name__ == '__main__':
    main()
