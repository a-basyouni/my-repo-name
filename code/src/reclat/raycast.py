"""Ray-constrained phantom: the LiDAR return of a car-sized box, sampled under
the real sensor's own ray pattern.

Step 1's injection (``attack.py``) moved a real car's points rigidly to a new
place, so the point density no longer matched the range. Here the sensor is
modelled from a real sweep (per-beam elevation and the azimuth step), a box is
placed at the target, and a return is emitted only where a real ray would hit
it. Real points behind the box are removed. The result has the density, range
and occlusion a real obstacle would produce, so it is a physically plausible
spoof rather than a diagnostic one.

Coordinates are the LiDAR frame: the sensor is at the origin.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class SensorModel:
    beam_elev: np.ndarray   # (B,) elevation of each beam, radians
    az_step: float          # median azimuth step within a beam, radians
    rings: np.ndarray       # (B,) ring index of each beam
    intensity: np.ndarray   # a pool of real intensities to sample returns from

    @classmethod
    def from_sweep(cls, pts: np.ndarray) -> 'SensorModel':
        rings = pts[:, 4].astype(int)
        uniq = np.unique(rings)
        r_xy = np.hypot(pts[:, 0], pts[:, 1])
        elev = np.arctan2(pts[:, 2], r_xy)
        az = np.arctan2(pts[:, 1], pts[:, 0])
        beam_elev, steps = [], []
        for r in uniq:
            m = rings == r
            beam_elev.append(float(np.median(elev[m])))
            a = np.sort(az[m])
            d = np.diff(a)
            steps.extend(d[(d > 0) & (d < np.radians(5))].tolist())
        return cls(np.array(beam_elev), float(np.median(steps)), uniq,
                   pts[:, 3].copy())


# p90 of real-car LiDAR return counts by range, measured on nuScenes mini
# (scripts/check_05 / its density probe, 5516 cars). Used to cap the phantom so
# it is never denser than a well-observed real car at the same range.
_BUDGET_R = np.array([7.5, 12.5, 17.5, 22.5, 27.5, 35.0, 45.0])
_BUDGET_N = np.array([752, 261, 107, 50, 27, 14, 8])


def realistic_budget(range_m: float) -> int:
    """Largest return count a real car yields at this range (p90)."""
    return int(np.interp(range_m, _BUDGET_R, _BUDGET_N))


def _rot_z(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def cast_box(sensor: SensorModel, center: np.ndarray, size: np.ndarray, yaw: float,
             max_points: int | None = None, rng: np.random.Generator | None = None) -> np.ndarray:
    """Return (M, 5) points a real sweep would get off a box at ``center``.

    ``size`` is (length, width, height); ``yaw`` rotates it about z. Only rays
    whose azimuth falls within the box's angular footprint are tested, so the
    density falls off with range on its own. ``max_points`` caps the return by
    random subsampling (an attacker with a limited spoofing budget).
    """
    rng = rng or np.random.default_rng(0)
    R = _rot_z(yaw)
    cx, cy = center[0], center[1]
    rng_xy = float(np.hypot(cx, cy))
    base_az = np.arctan2(cy, cx)
    # angular half-width of the box seen from the sensor, plus margin
    half = np.arctan2(float(np.hypot(size[0], size[1])) / 2, max(rng_xy, 1.0)) + sensor.az_step
    n_az = max(int(2 * half / sensor.az_step), 1)
    az = base_az + np.linspace(-half, half, n_az)

    # all (beam, azimuth) rays in the footprint
    E, A = np.meshgrid(sensor.beam_elev, az, indexing='ij')
    ring_grid = np.broadcast_to(sensor.rings[:, None], E.shape)
    ce = np.cos(E)
    d = np.stack([ce * np.cos(A), ce * np.sin(A), np.sin(E)], axis=-1).reshape(-1, 3)
    ring_flat = ring_grid.reshape(-1)

    # ray-OBB (slab) in the box's local frame; sensor at origin
    h = np.asarray(size, dtype=np.float64) / 2
    o_l = -R.T @ np.asarray(center, dtype=np.float64)       # origin in local frame
    d_l = d @ R                                             # directions in local frame
    with np.errstate(divide='ignore', invalid='ignore'):
        inv = 1.0 / d_l
        t1 = (-h - o_l) * inv
        t2 = (h - o_l) * inv
    tmin = np.nanmax(np.minimum(t1, t2), axis=1)
    tmax = np.nanmin(np.maximum(t1, t2), axis=1)
    hit = (tmax >= np.maximum(tmin, 0)) & (tmax > 0)
    t = np.where(tmin > 0, tmin, tmax)                     # first surface ahead of the sensor
    hit &= t > 0
    if not hit.any():
        return np.zeros((0, 5), dtype=np.float32)

    p = d[hit] * t[hit][:, None]
    r_ring = ring_flat[hit]
    inten = rng.choice(sensor.intensity, size=len(p))
    out = np.concatenate([p, inten[:, None], r_ring[:, None].astype(np.float32)], axis=1).astype(np.float32)
    if max_points is not None and len(out) > max_points:
        out = out[rng.choice(len(out), max_points, replace=False)]
    return out


def occlude(cloud: np.ndarray, phantom: np.ndarray, az_tol: float) -> np.ndarray:
    """Drop real points that sit behind the phantom on the same ray.

    A real point is removed if, on its own ring and within ``az_tol`` azimuth of
    a phantom return, its range is greater than that return's range.
    """
    if len(phantom) == 0:
        return cloud
    keep = np.ones(len(cloud), bool)
    cr = cloud[:, 4].astype(int)
    c_az = np.arctan2(cloud[:, 1], cloud[:, 0])
    c_rng = np.hypot(cloud[:, 0], cloud[:, 1])
    pr = phantom[:, 4].astype(int)
    p_az = np.arctan2(phantom[:, 1], phantom[:, 0])
    p_rng = np.hypot(phantom[:, 0], phantom[:, 1])
    for ring in np.unique(pr):
        pm = pr == ring
        if not pm.any():
            continue
        pa = np.sort(p_az[pm])
        pr_sorted = p_rng[pm][np.argsort(p_az[pm])]
        cm = np.where(cr == ring)[0]
        if not len(cm):
            continue
        idx = np.searchsorted(pa, c_az[cm])
        idx = np.clip(idx, 1, len(pa) - 1)
        # nearest phantom azimuth (left or right neighbour)
        left = pa[idx - 1]
        right = pa[idx]
        use_left = np.abs(c_az[cm] - left) < np.abs(c_az[cm] - right)
        near_az = np.where(use_left, left, right)
        near_rng = np.where(use_left, pr_sorted[idx - 1], pr_sorted[idx])
        behind = (np.abs(c_az[cm] - near_az) < az_tol) & (c_rng[cm] > near_rng)
        keep[cm[behind]] = False
    return cloud[keep]
