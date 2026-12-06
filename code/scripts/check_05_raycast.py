"""Check the ray-constrained phantom against real car returns.

1. Cast a car-box where a real, well-seen car actually is, and compare the
   number of returns and the range profile to that real car's points.
2. Cast the same box at 8/12/20/30/40 m and confirm the return count falls off
   the way the sensor-geometry estimate (check_04) predicted.
3. Confirm occlusion removes real points behind the box and nothing in front.

Run:  conda activate reclat && python scripts/check_05_raycast.py
"""
import sys
from pathlib import Path

import numpy as np
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.geometry_utils import points_in_box

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from reclat.data import SceneStream  # noqa: E402
from reclat.raycast import SensorModel, cast_box, occlude  # noqa: E402

DATAROOT = '/home/abdallah/data/nuscenes'


def main():
    nusc = NuScenes('v1.0-mini', DATAROOT, verbose=False)
    stream = SceneStream(nusc, 0)
    pts = stream.load(60)
    sensor = SensorModel.from_sweep(pts)
    print(f'sensor: {len(sensor.beam_elev)} beams, az step {np.degrees(sensor.az_step):.3f} deg')

    # find a real, well-observed car in a key frame of this scene
    sample = nusc.get('sample', nusc.get('sample_data', stream.frames[0].token)['sample_token'])
    sd_tok = sample['data']['LIDAR_TOP']
    path, boxes, _ = nusc.get_sample_data(sd_tok)
    real = np.fromfile(path, dtype=np.float32).reshape(-1, 5)
    sensor_r = SensorModel.from_sweep(real)
    best = None
    for b in boxes:
        if not b.name.startswith('vehicle.car'):
            continue
        inside = real[points_in_box(b, real[:, :3].T)]
        rng = float(np.hypot(b.center[0], b.center[1]))
        if 6 < rng < 25 and (best is None or len(inside) > len(best[1])):
            best = (b, inside, rng)
    if best is None:
        print('no suitable real car; skipping comparison 1')
    else:
        b, inside, rng = best
        size = np.array([b.wlh[1], b.wlh[0], b.wlh[2]])   # l, w, h  (wlh = width,length,height)
        yaw = b.orientation.yaw_pitch_roll[0]
        cast = cast_box(sensor_r, b.center, size, yaw)
        print(f'\n== 1. real car at {rng:.1f} m: {len(inside)} real returns, '
              f'{len(cast)} cast returns (car-box {size[0]:.1f}x{size[1]:.1f}x{size[2]:.1f} m) ==')
        print(f'   range  real  p50 {np.median(np.hypot(inside[:,0],inside[:,1])):.1f} m  '
              f'cast p50 {np.median(np.hypot(cast[:,0],cast[:,1])):.1f} m')
        print(f'   rings  real  {np.unique(inside[:,4].astype(int)).size}  '
              f'cast {np.unique(cast[:,4].astype(int)).size}')

    print('\n== 2. return count vs range (car-box 4.5x1.9x1.6 m, broadside) ==')
    size = np.array([4.5, 1.9, 1.6])
    for rng in (8, 12, 20, 30, 40):
        center = np.array([rng, 0.0, -1.4])   # ~ground level below a 1.8 m sensor
        c = cast_box(sensor, center, size, yaw=np.pi / 2)   # broadside to the sensor
        print(f'   {rng:>3} m: {len(c):>4} returns, {np.unique(c[:,4].astype(int)).size} rings')

    print('\n== 3. occlusion ==')
    center = np.array([12.0, 0.0, -1.4])
    c = cast_box(sensor, center, size, yaw=np.pi / 2)
    merged = np.concatenate([pts, c])
    after = occlude(merged, c, az_tol=sensor.az_step)
    removed = len(merged) - len(after)
    # a removed point should be farther than the box and roughly behind it
    beyond = pts[(np.hypot(pts[:, 0], pts[:, 1]) > 12) &
                 (np.abs(np.arctan2(pts[:, 1], pts[:, 0])) < np.arctan2(1.0, 12))]
    print(f'   injected {len(c)} points, occlusion removed {removed} real points '
          f'(real points beyond 12 m within the footprint: {len(beyond)})')


if __name__ == '__main__':
    main()
