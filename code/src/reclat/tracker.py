"""CenterPoint's greedy velocity tracker, reimplemented.

Follows ``tools/nusc_tracking/pub_tracker.py`` of github.com/tianweiy/CenterPoint
(greedy matching, ``hungarian=False``) step for step. Differences: boxes arrive
as arrays in the global frame instead of nuScenes result dicts, and the tracker
state can be copied out and put back, which the state-swap experiments need.

Behaviour worth knowing, all inherited from the original:
- every detection is tracked, whatever its score;
- a track that misses a detection is kept in memory, moved along its last
  velocity, and marked ``active = 0``; it is dropped once ``age`` reaches
  ``max_age``, so it survives ``max_age - 1`` consecutive misses;
- the reference evaluation script writes out only tracks with ``active > 0``.
"""
import copy
from dataclasses import dataclass

import numpy as np

from .model import CLASSES

TRACKING_NAMES = ['bicycle', 'bus', 'car', 'motorcycle', 'pedestrian', 'trailer', 'truck']
# matching gate in metres, per class; the original calls it the 99.9th percentile
# of the velocity error over 0.5 s (one key-frame interval)
GATE = {'car': 4, 'truck': 4, 'bus': 5.5, 'trailer': 3, 'pedestrian': 1, 'motorcycle': 13, 'bicycle': 3}


@dataclass
class Track:
    id: int
    ct: np.ndarray        # (2,) centre in the global frame
    step: np.ndarray      # (2,) velocity * time lag at the last match; used to coast
    name: str
    score: float          # detection score at the last match
    age: int              # 1 when matched this step, +1 per missed step
    active: int           # consecutive matched steps; 0 while coasting
    born: float           # time of the first detection


def greedy_assignment(dist: np.ndarray) -> list[tuple[int, int]]:
    """Each detection, in input order, takes its nearest free track."""
    matches = []
    if dist.shape[1] == 0:
        return matches
    for i in range(dist.shape[0]):
        j = int(dist[i].argmin())
        if dist[i, j] < 1e16:
            dist[:, j] = 1e18
            matches.append((i, j))
    return matches


class Tracker:
    def __init__(self, max_age: int = 3):
        self.max_age = max_age
        self.reset()

    def reset(self):
        self.id_count = 0
        self.tracks: list[Track] = []
        self.last_time = None

    def get_state(self):
        return copy.deepcopy((self.id_count, self.tracks, self.last_time))

    def set_state(self, state):
        self.id_count, self.tracks, self.last_time = copy.deepcopy(state)

    def step(self, centers: np.ndarray, velocities: np.ndarray, scores: np.ndarray,
             labels: np.ndarray, time: float) -> list[Track]:
        """Advance one frame. ``centers`` and ``velocities`` are (N, 2), global frame."""
        lag = 0.0 if self.last_time is None else time - self.last_time
        self.last_time = time
        keep = [i for i, l in enumerate(labels) if CLASSES[l] in TRACKING_NAMES]
        if not keep:
            self.tracks = []
            return []
        ct, vel, names = centers[keep], velocities[keep], [CLASSES[labels[i]] for i in keep]
        back = ct - vel * lag     # where each detection was one frame ago

        N, M = len(keep), len(self.tracks)
        matches = []
        if M:
            prev = np.array([t.ct for t in self.tracks])
            dist = np.linalg.norm(back[:, None] - prev[None], axis=2)
            gate = np.array([GATE[n] for n in names])[:, None]
            other = np.array([[n != t.name for t in self.tracks] for n in names])
            matches = greedy_assignment(dist + ((dist > gate) | other) * 1e18)
        matched_d = {i for i, _ in matches}
        matched_t = {j for _, j in matches}

        out = []
        for i, j in matches:
            old = self.tracks[j]
            out.append(Track(old.id, ct[i], vel[i] * lag, names[i], float(scores[keep[i]]),
                             1, old.active + 1, old.born))
        for i in range(N):
            if i not in matched_d:
                self.id_count += 1
                out.append(Track(self.id_count, ct[i], vel[i] * lag, names[i],
                                 float(scores[keep[i]]), 1, 1, time))
        for j in range(M):
            if j not in matched_t and self.tracks[j].age < self.max_age:
                t = self.tracks[j]
                out.append(Track(t.id, t.ct + t.step, t.step, t.name, t.score, t.age + 1, 0, t.born))
        self.tracks = out
        return out
