"""Excess error between an attacked run and its matched clean run."""
import numpy as np

from .model import Detections


def unmatched(a: Detections, b: Detections, dist: float = 2.0) -> int:
    """Number of boxes in ``a`` with no same-class box in ``b`` within ``dist`` metres."""
    if len(a.scores) == 0:
        return 0
    if len(b.scores) == 0:
        return len(a.scores)
    d = np.linalg.norm(a.boxes[:, None, :2] - b.boxes[None, :, :2], axis=2)
    same = a.labels[:, None] == b.labels[None, :]
    return int((~((d < dist) & same).any(axis=1)).sum())


def excess_error(attacked: Detections, clean: Detections, score_thr: float = 0.3) -> tuple[int, int]:
    """(extra, missing): detections only in the attacked run, and only in the clean run."""
    a, c = attacked.above(score_thr), clean.above(score_thr)
    return unmatched(a, c), unmatched(c, a)


def score_near(d: Detections, center: np.ndarray, radius: float = 2.5) -> float:
    """Highest detection score within ``radius`` metres of a point (0 if none)."""
    if len(d.scores) == 0:
        return 0.0
    near = np.linalg.norm(d.boxes[:, :2] - center[:2], axis=1) < radius
    return float(d.scores[near].max()) if near.any() else 0.0


def recovery_frames(delta: list[float], last_attacked: int, tau: float = 0.0) -> int:
    """Frames after ``last_attacked`` until excess error stays at or below ``tau``.

    ``delta`` is indexed like the run. Returns 0 if the first clean frame is
    already recovered, and -1 if the run ends before recovery.
    """
    post = delta[last_attacked + 1:]
    bad = [k for k, v in enumerate(post) if v > tau]
    if not bad:
        return 0
    return -1 if bad[-1] == len(post) - 1 else bad[-1] + 1
