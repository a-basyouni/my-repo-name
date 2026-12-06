"""Check: are JDT3D's carried track_instances.bboxes in metric LiDAR coords?

The point-support defence (reclat.jdt3d._drop_unsupported) compares a carried
query's box centre to the current sweep's points, which is only valid if
track_instances.bboxes[:, :2] are metres in the LiDAR frame (not normalised to
pc_range). Run a few frames and print the ranges side by side.

Run: conda activate reclat && python scripts/check_06_bbox_coords.py
"""
import sys
from pathlib import Path

import numpy as np
from nuscenes.nuscenes import NuScenes

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from reclat.data import SceneStream, assemble  # noqa: E402
from reclat.jdt3d import JDT3DTracker  # noqa: E402

nusc = NuScenes('v1.0-mini', '/home/abdallah/data/nuscenes', verbose=False)
stream = SceneStream(nusc, 0)
trk = JDT3DTracker()
clouds = {j: stream.load(j) for j in range(len(stream))}
print('pc_range:', trk.pc_range)
trk.reset()
keys = [i for i, f in enumerate(stream.frames) if f.is_key_frame and i >= trk.n_sweeps]
for i in keys[:6]:
    pts = assemble(stream, i, clouds, n_sweeps=trk.n_sweeps, pc_range=trk.pc_range)
    out = trk(pts, stream.frames[i].timestamp, stream.frames[i].lidar2global)
    ti = trk.rt.track_instances
    pxy = pts[:, :2]
    print(f'\nframe {i}: points x[{pxy[:,0].min():.1f},{pxy[:,0].max():.1f}] '
          f'y[{pxy[:,1].min():.1f},{pxy[:,1].max():.1f}] | output boxes {len(out.scores)}')
    if ti is not None and len(ti):
        b = ti.bboxes[:, :2].detach().cpu().numpy()
        print(f'  carried track_instances n={len(ti)}  bbox xy '
              f'x[{b[:,0].min():.2f},{b[:,0].max():.2f}] y[{b[:,1].min():.2f},{b[:,1].max():.2f}]')
        # compare a carried box centre to the output box centre of the same thing
        if len(out.scores):
            print(f'  sample carried centre {b[0]}  |  sample output centre {out.boxes[0,:2]}')
