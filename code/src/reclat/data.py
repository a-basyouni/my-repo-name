"""Frame-by-frame access to a nuScenes scene at the LiDAR sweep rate (20 Hz).

The detector input at frame i is the current sweep plus the previous
``n_sweeps`` sweeps moved into the current LiDAR frame. That list of raw
sweeps is the "point queue": the first kind of carried state in the study.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from nuscenes.nuscenes import NuScenes
from pyquaternion import Quaternion

PC_RANGE = np.array([-51.2, -51.2, -5.0, 51.2, 51.2, 3.0], dtype=np.float32)
LOAD_DIM = 5  # x, y, z, intensity, ring


def _pose(rec: dict) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Quaternion(rec['rotation']).rotation_matrix
    T[:3, 3] = rec['translation']
    return T


@dataclass
class Frame:
    token: str
    timestamp: float       # seconds
    path: Path
    is_key_frame: bool
    lidar2global: np.ndarray  # 4x4, float64


class SceneStream:
    """All LIDAR_TOP sweeps of one scene, in time order."""

    def __init__(self, nusc: NuScenes, scene_index: int):
        self.nusc = nusc
        scene = nusc.scene[scene_index]
        self.name = scene['name']
        sample = nusc.get('sample', scene['first_sample_token'])
        token = sample['data']['LIDAR_TOP']
        self.frames: list[Frame] = []
        while token:
            sd = nusc.get('sample_data', token)
            cs = nusc.get('calibrated_sensor', sd['calibrated_sensor_token'])
            ep = nusc.get('ego_pose', sd['ego_pose_token'])
            self.frames.append(Frame(
                token=token,
                timestamp=sd['timestamp'] / 1e6,
                path=Path(nusc.dataroot) / sd['filename'],
                is_key_frame=sd['is_key_frame'],
                lidar2global=_pose(ep) @ _pose(cs),
            ))
            token = sd['next']

    def __len__(self) -> int:
        return len(self.frames)

    def load(self, i: int) -> np.ndarray:
        """Raw sweep i as (N, 5) float32 in its own LiDAR frame."""
        return np.fromfile(self.frames[i].path, dtype=np.float32).reshape(-1, LOAD_DIM)

    def transform(self, src: int, dst: int) -> np.ndarray:
        """4x4 transform taking points in LiDAR frame ``src`` to LiDAR frame ``dst``."""
        return np.linalg.inv(self.frames[dst].lidar2global) @ self.frames[src].lidar2global


def remove_close(points: np.ndarray, radius: float = 1.0) -> np.ndarray:
    close = (np.abs(points[:, 0]) < radius) & (np.abs(points[:, 1]) < radius)
    return points[~close]


def assemble(stream: SceneStream, i: int, clouds: dict[int, np.ndarray],
             n_sweeps: int = 9, pc_range: np.ndarray | None = None) -> np.ndarray:
    """Build the detector input for frame i from the point queue.

    ``clouds`` maps frame index to its raw (N, 5) sweep, which may have been
    modified by an attack. Matches MMDetection3D's LoadPointsFromMultiSweeps
    (test mode) followed by PointsRangeFilter: column 4 becomes the time lag.
    """
    cur = clouds[i].copy()
    cur[:, 4] = 0.0
    parts = [cur]
    for j in range(i - 1, max(i - 1 - n_sweeps, -1), -1):
        p = remove_close(clouds[j].copy())
        T = stream.transform(j, i)
        p[:, :3] = p[:, :3] @ T[:3, :3].T.astype(np.float32) + T[:3, 3].astype(np.float32)
        p[:, 4] = stream.frames[i].timestamp - stream.frames[j].timestamp
        parts.append(p)
    pts = np.concatenate(parts, axis=0)
    r = PC_RANGE if pc_range is None else pc_range
    keep = np.all((pts[:, :3] > r[:3]) & (pts[:, :3] < r[3:]), axis=1)
    return pts[keep]
