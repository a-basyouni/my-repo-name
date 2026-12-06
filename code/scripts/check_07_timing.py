"""Verify attack/residual durations from the actual sweep timestamps.

Reviewers asked that the 0.5 s attack duration and the dirty/follow split be
verified from the real sweep timestamps, not the nominal 20 Hz rate, and that
``spoof ends'' be separated from ``input fully clean''. This prints, for a scene,
the timeline in seconds from the exact LiDAR timestamps.

Run: conda activate reclat && python scripts/check_07_timing.py --scene scene-0969 \
         --version v1.0-trainval --dataroot ~/data/nuscenes_trainval
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from nuscenes.nuscenes import NuScenes

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from reclat.data import SceneStream  # noqa: E402

N_SWEEPS, ATTACK_KEY, AFTER, K = 10, 16, 6, 10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene', default='scene-0969')
    ap.add_argument('--version', default='v1.0-trainval')
    ap.add_argument('--dataroot', default='/home/abdallah/data/nuscenes_trainval')
    args = ap.parse_args()
    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    names = [s['name'] for s in nusc.scene]
    stream = SceneStream(nusc, names.index(args.scene))
    t = [f.timestamp for f in stream.frames]   # seconds
    keys = [i for i, f in enumerate(stream.frames) if f.is_key_frame and i >= N_SWEEPS]
    k0 = keys[ATTACK_KEY]
    attacked = list(range(k0 - K, k0))
    dirty = [i for i in keys if any(j in attacked for j in range(i - N_SWEEPS, i + 1))]
    follow = [i for i in keys if i > dirty[-1]][:AFTER]

    # median sweep interval
    dt = float(np.median(np.diff(t[:200])))
    print(f"scene {args.scene}: median sweep interval {dt*1000:.1f} ms ({1/dt:.1f} Hz); "
          f"key-frame cadence {(t[keys[1]]-t[keys[0]]):.3f} s")
    print(f"first modified sweep  (k0-{K}): t = {t[attacked[0]]-t[k0]:+.3f} s rel. k0")
    print(f"last modified sweep   (k0-1):  t = {t[attacked[-1]]-t[k0]:+.3f} s")
    print(f"spoof duration (first..last modified sweep) = {t[attacked[-1]]-t[attacked[0]]:.3f} s "
          f"({K} sweeps)")
    print(f"last tracker input still containing injected points (last dirty key) = "
          f"{t[dirty[-1]]-t[k0]:+.3f} s")
    print(f"first fully-clean tracker input (follow[0]) = {t[follow[0]]-t[k0]:+.3f} s")
    print(f"=> gap between 'spoof ends' and 'input fully clean' = "
          f"{t[follow[0]]-t[attacked[-1]]:.3f} s (buffer clearing)")
    print(f"follow window measured = {t[follow[-1]]-t[follow[0]]:.3f} s over {len(follow)} key frames")


if __name__ == '__main__':
    main()
