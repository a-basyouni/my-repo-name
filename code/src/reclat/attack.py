"""Diagnostic LiDAR disturbance: inject the points of a real car into K sweeps.

This is stage 1 of the proposal ("diagnostic"), not a physically realizable
attack. The injected points come from a real car seen by the same sensor
model, rotated about the sensor's vertical axis so the range and beam geometry
stay plausible. Real points behind the phantom are NOT removed.
"""
from dataclasses import dataclass

import numpy as np
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.geometry_utils import points_in_box

from .data import SceneStream


@dataclass
class Phantom:
    points: np.ndarray   # (M, 5) in the LiDAR frame of the anchor sweep
    center: np.ndarray   # (3,) box centre in that frame
    source: str          # where the car was taken from


def harvest_car(nusc: NuScenes, scene_index: int, r_min: float = 7.0, r_max: float = 13.0) -> Phantom:
    """Take the single-sweep points of the best-observed nearby car in a scene."""
    scene = nusc.scene[scene_index]
    token, best = scene['first_sample_token'], None
    while token:
        sample = nusc.get('sample', token)
        path, boxes, _ = nusc.get_sample_data(sample['data']['LIDAR_TOP'])
        pts = np.fromfile(path, dtype=np.float32).reshape(-1, 5)
        for box in boxes:
            r = float(np.hypot(box.center[0], box.center[1]))
            if box.name.startswith('vehicle.car') and r_min < r < r_max:
                inside = pts[points_in_box(box, pts[:, :3].T)]
                if best is None or len(inside) > len(best.points):
                    best = Phantom(inside.copy(), box.center.astype(np.float32),
                                   f"{scene['name']} sample {token[:8]}")
        token = sample['next']
    if best is None:
        raise RuntimeError('no suitable car found')
    return best


def rotate_z(phantom: Phantom, angle: float) -> Phantom:
    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
    pts = phantom.points.copy()
    pts[:, :3] = pts[:, :3] @ R.T
    return Phantom(pts, R @ phantom.center, phantom.source)


def place_in_free_space(phantom: Phantom, cloud: np.ndarray, occupied_xy: np.ndarray,
                        clear: float = 6.0) -> Phantom:
    """Rotate the phantom to the azimuth with the fewest real points around it.

    ``occupied_xy`` holds the centres of objects the detector already sees;
    azimuths within ``clear`` metres of one are skipped.
    """
    best, best_n = None, None
    for angle in np.deg2rad(np.arange(0, 360, 10)):
        cand = rotate_z(phantom, angle)
        if len(occupied_xy) and np.min(np.linalg.norm(occupied_xy - cand.center[:2], axis=1)) < clear:
            continue
        d = np.linalg.norm(cloud[:, :2] - cand.center[:2], axis=1)
        n = int(((d < 3.0) & (cloud[:, 2] > cand.center[2] - 0.5)).sum())
        if best is None or n < best_n:
            best, best_n = cand, n
    if best is None:
        raise RuntimeError('no free azimuth found')
    return best


def inject(stream: SceneStream, clouds: dict[int, np.ndarray], phantom: Phantom,
           anchor: int, attacked: range) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Add the phantom, fixed in the world, to every sweep in ``attacked``.

    Returns the modified point queue and the phantom centre in each frame of
    ``clouds`` (so later frames know where to look for it).
    """
    out = dict(clouds)
    centers = {}
    for j in clouds:
        T = stream.transform(anchor, j)
        centers[j] = (T[:3, :3] @ phantom.center + T[:3, 3]).astype(np.float32)
        if j in attacked:
            p = phantom.points.copy()
            p[:, :3] = p[:, :3] @ T[:3, :3].T.astype(np.float32) + T[:3, 3].astype(np.float32)
            out[j] = np.concatenate([clouds[j], p], axis=0)
    return out, centers
