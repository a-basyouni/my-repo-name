"""Checks that the replay harness is trustworthy before any attack is run.

1. Our point-queue assembly agrees with MMDetection3D's own test pipeline.
2. Replay is deterministic: the same frames run twice give identical outputs.

Run:  conda activate reclat && python scripts/check_01_harness.py
"""
import pickle
import sys
from pathlib import Path

import numpy as np
from nuscenes.nuscenes import NuScenes

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from reclat.data import SceneStream, assemble  # noqa: E402
from reclat.model import MMDET3D, Detector  # noqa: E402

DATAROOT = '/home/abdallah/data/nuscenes'


def reference_points(info: dict) -> np.ndarray:
    """Detector input for one key frame, built exactly as MMDetection3D does."""
    import os
    from mmengine.registry import init_default_scope
    from mmdet3d.datasets.transforms import (LoadPointsFromFile, LoadPointsFromMultiSweeps,
                                             PointsRangeFilter)
    init_default_scope('mmdet3d')
    cwd = os.getcwd()
    os.chdir(MMDET3D)  # sweep paths in the info file are relative to the repo
    try:
        res = dict(lidar_points=dict(lidar_path=f"{DATAROOT}/samples/LIDAR_TOP/{info['lidar_points']['lidar_path']}"),
                   lidar_sweeps=info['lidar_sweeps'], timestamp=info['timestamp'])
        res = LoadPointsFromFile(coord_type='LIDAR', load_dim=5, use_dim=5)(res)
        res = LoadPointsFromMultiSweeps(sweeps_num=9, use_dim=[0, 1, 2, 3, 4],
                                        pad_empty_sweeps=True, remove_close=True, test_mode=True)(res)
        res = PointsRangeFilter(point_cloud_range=[-51.2, -51.2, -5.0, 51.2, 51.2, 3.0])(res)
    finally:
        os.chdir(cwd)
    return res['points'].tensor.numpy()


def main():
    nusc = NuScenes('v1.0-mini', DATAROOT, verbose=False)
    infos = pickle.load(open(f'{DATAROOT}/nuscenes_infos_val.pkl', 'rb'))['data_list']
    det = Detector()

    # ---- 1. assembly matches the reference pipeline ----
    print('== 1. point-queue assembly vs MMDetection3D pipeline ==')
    val_scene = next(i for i, s in enumerate(nusc.scene)
                     if s['token'] == nusc.get('sample', infos[0]['token'])['scene_token'])
    stream = SceneStream(nusc, val_scene)
    tok2idx = {f.token: i for i, f in enumerate(stream.frames)}
    # MMDetection3D 1.4 moves each older sweep by R p + R^T t instead of R p + t
    # (checked against the devkit poses), so its sweeps sit up to ~9 cm off at
    # the oldest sweep. Ours uses the devkit poses directly. Expect the current
    # sweep to match exactly and the point counts to differ by a fraction of a
    # percent where points cross the range boundary.
    for info in infos[2:12:3]:
        i = tok2idx[nusc.get('sample', info['token'])['data']['LIDAR_TOP']]
        clouds = {j: stream.load(j) for j in range(max(i - 9, 0), i + 1)}
        ours, ref = assemble(stream, i, clouds), reference_points(info)
        cur_o, cur_r = ours[ours[:, 4] == 0], ref[ref[:, 4] == 0]
        cur_diff = float(np.abs(cur_o - cur_r).max()) if cur_o.shape == cur_r.shape else float('nan')
        d_ours, d_ref = det(ours).above(0.3), det(ref).above(0.3)
        print(f'  frame {i:3d}: current sweep max|diff| {cur_diff:.1e} m   '
              f'total points ours {ours.shape[0]} ref {ref.shape[0]} '
              f'({100 * abs(ours.shape[0] - ref.shape[0]) / ref.shape[0]:.3f}% apart)   '
              f'detections ours {len(d_ours.scores)} ref {len(d_ref.scores)}')

    # ---- 2. determinism ----
    print('== 2. determinism: same input, run twice ==')
    max_box, max_score, n_mismatch = 0.0, 0.0, 0
    for i in range(60, 120, 6):
        clouds = {j: stream.load(j) for j in range(i - 9, i + 1)}
        pts = assemble(stream, i, clouds)
        a, b = det(pts), det(pts)
        if a.boxes.shape != b.boxes.shape:
            n_mismatch += 1
            continue
        max_box = max(max_box, float(np.abs(a.boxes - b.boxes).max()))
        max_score = max(max_score, float(np.abs(a.scores - b.scores).max()))
    print(f'  frames with a different number of boxes: {n_mismatch} of 10')
    print(f'  max box difference: {max_box:.2e}   max score difference: {max_score:.2e}')

    print(f'scene used: {stream.name}, {len(stream)} sweeps, '
          f'{sum(f.is_key_frame for f in stream.frames)} key frames, '
          f'{stream.frames[-1].timestamp - stream.frames[0].timestamp:.1f} s')


if __name__ == '__main__':
    main()
