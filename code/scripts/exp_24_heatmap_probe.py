"""Probe: does JDT3D's own fresh-detection heatmap survive the attack at the victim?

The intrinsic-fix question. JDT3D seeds fresh detection queries from a CenterPoint-style
``dense_heatmap`` on the CURRENT BEV features (independent of the carried track query). If,
on the clean follow frames where the victim is erased, that heatmap still peaks at the
victim, an internal override could recover the object (intrinsic fix viable). If the decoy's
occlusion suppresses the victim's heatmap too, no internal signal exists and only
redundancy / another sensor can help.

We monkeypatch the model to stash ``dense_heatmap`` each frame, reproduce the audited
erasure on scene-0100, and compare the heatmap response at the victim (clean vs attacked)
on the erased follow frames. GPU.

Run: conda activate reclat && python scripts/exp_24_heatmap_probe.py \
        --scene scene-0100 --version v1.0-trainval --dataroot ~/data/nuscenes_trainval
"""
import argparse
import csv as _csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from exp_06_jdt3d_optimized_attack import ACTIVE, CAR, find  # noqa: E402
from reclat.data import SceneStream, assemble  # noqa: E402
from reclat.jdt3d import JDT3DTracker  # noqa: E402
from reclat.paths import table_path, timestamp  # noqa: E402
from reclat.raycast import SensorModel, cast_box, occlude, realistic_budget  # noqa: E402

AUDIT, AUDIT_RUN = 'exp23_oracle_audit', '20261125_022215'  # full-150-val audit (83 victims, 28 erased)
K, AFTER, ATTACK_KEY = 10, 6, 16
DISTANCES, ANGLES, YAWS = (0.0, 1.5, 3.0), 6, 3


def build_placements():
    out = []
    for dist in DISTANCES:
        bearings = [0.0] if dist == 0 else [2 * np.pi * n / ANGLES for n in range(ANGLES)]
        for ang in bearings:
            for yn in range(YAWS):
                out.append((dist, ang, np.pi * yn / YAWS))
    return out


def stable_rng(*parts):
    h = hashlib.sha256('|'.join(str(p) for p in parts).encode()).hexdigest()
    return np.random.default_rng(int(h[:16], 16))


def inject(stream, clouds, center_a, yaw_a, anchor, attacked, rng):
    out = dict(clouds)
    budget = realistic_budget(float(np.hypot(center_a[0], center_a[1])))
    for j in clouds:
        if j not in attacked:
            continue
        T = stream.transform(anchor, j)
        cj = (T[:3, :3] @ center_a + T[:3, 3]).astype(np.float32)
        dyaw = np.arctan2(T[1, 0], T[0, 0])
        sensor = SensorModel.from_sweep(clouds[j])
        ph = cast_box(sensor, cj, CAR, yaw_a + dyaw, max_points=budget, rng=rng)
        out[j] = occlude(np.concatenate([clouds[j], ph]), ph, sensor.az_step)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene', default='scene-0100')
    ap.add_argument('--version', default='v1.0-trainval')
    ap.add_argument('--dataroot', default='/home/abdallah/data/nuscenes_trainval')
    args = ap.parse_args()

    aud = [r for r in _csv.DictReader(open(ROOT / 'results/tables' / AUDIT / f'victims_{AUDIT_RUN}.csv'))
           if r['scene'] == args.scene and int(r['sel_erased']) > 0]
    v = max(aud, key=lambda r: int(r['sel_frames']))
    best_pidx = int(v['best_pidx'])
    vid = v['victim']
    print(f"victim {vid} {v['vclass']} conf {v['clean_score']} sel_frames {v['sel_frames']}", flush=True)

    from nuscenes.nuscenes import NuScenes
    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    names = [s['name'] for s in nusc.scene]
    trk = JDT3DTracker()
    pcr = trk.pc_range

    # monkeypatch: stash the dense_heatmap produced each frame
    stash = {}
    orig = trk.model.generate_heatmap_query_instance

    def wrapped(feats):
        inst, hm = orig(feats)
        stash['hm'] = None if hm is None else hm.detach().float().cpu().numpy()[0]   # (C,H,W)
        return inst, hm
    trk.model.generate_heatmap_query_instance = wrapped

    # map a metric (x,y) to a heatmap cell under a chosen orientation (swap axes, flip x, flip y)
    def to_cell(x, y, H, W, orient):
        swap, fx, fy = orient
        nx = (x - pcr[0]) / (pcr[3] - pcr[0]); ny = (y - pcr[1]) / (pcr[4] - pcr[1])
        if fx:
            nx = 1 - nx
        if fy:
            ny = 1 - ny
        if swap:
            nx, ny = ny, nx
        return int(np.clip(ny * H, 0, H - 1)), int(np.clip(nx * W, 0, W - 1))

    ORIENTS = [(s, fx, fy) for s in (0, 1) for fx in (0, 1) for fy in (0, 1)]

    def hm_window(hm, row, col, win=3):
        H, W = hm.shape[1], hm.shape[2]
        r0, r1 = max(0, row - win), min(H, row + win + 1)
        c0, c1 = max(0, col - win), min(W, col + win + 1)
        return float(hm[:, r0:r1, c0:c1].max())

    stream = SceneStream(nusc, names.index(args.scene))
    keys = [i for i, f in enumerate(stream.frames) if f.is_key_frame and i >= trk.n_sweeps]
    clouds = {j: stream.load(j) for j in range(len(stream))}
    cache = {}

    def step(cl, i, clean_input):
        if clean_input:
            if i not in cache:
                cache[i] = assemble(stream, i, clouds, n_sweeps=trk.n_sweeps, pc_range=trk.pc_range)
            pts = cache[i]
        else:
            pts = assemble(stream, i, cl, n_sweeps=trk.n_sweeps, pc_range=trk.pc_range)
        f = stream.frames[i]
        return trk(pts, f.timestamp, f.lidar2global)

    trk.reset()
    before, clean, clean_hm = {}, {}, {}
    for i in keys:
        before[i] = trk.get_state()
        clean[i] = step(clouds, i, True)
        clean_hm[i] = stash.get('hm')

    a = ATTACK_KEY; k0 = keys[a]
    attacked = range(k0 - K, k0)
    dirty = [i for i in keys if any(j in attacked for j in range(i - trk.n_sweeps, i + 1))]
    follow = [i for i in keys if i > dirty[-1]][:AFTER]
    vbox = {i: clean[i].boxes[clean[i].ids.index(vid)] for i in [k0] + follow if vid in clean[i].ids}
    vlabel = int(clean[k0].labels[clean[k0].ids.index(vid)])

    bd, ba, byaw = build_placements()[best_pidx]
    center = (vbox[k0][:3] + np.array([bd * np.cos(ba), bd * np.sin(ba), 0.0])).astype(np.float32)
    rng = stable_rng(0, args.scene, vid, best_pidx)
    atk = inject(stream, clouds, center, byaw, k0, attacked, rng)
    trk.set_state(before[dirty[0]])
    atk_hm, atk_out = {}, {}
    for i in dirty:
        step(atk, i, False)
    for i in follow:
        atk_out[i] = step(clouds, i, True)      # clean input, corrupted state
        atk_hm[i] = stash.get('hm')

    # calibrate orientation on k0 (victim is tracked there -> its heatmap must be strong)
    hk0 = clean_hm.get(k0)
    vx0, vy0 = float(vbox[k0][0]), float(vbox[k0][1])
    orient, best_resp = ORIENTS[0], -1.0
    if hk0 is not None:
        H, W = hk0.shape[1], hk0.shape[2]
        for o in ORIENTS:
            r, c = to_cell(vx0, vy0, H, W, o)
            resp = hm_window(hk0, r, c)
            if resp > best_resp:
                best_resp, orient = resp, o
        print(f'calibrated orientation {orient}: clean k0 heatmap at victim={best_resp:.3f} '
              f'(global max {float(hk0.max()):.3f})', flush=True)

    def at_victim(hm, x, y):
        if hm is None:
            return None
        r, c = to_cell(x, y, hm.shape[1], hm.shape[2], orient)
        return round(hm_window(hm, r, c), 3)

    rows = []
    for i in follow:
        if i not in vbox:
            continue
        vx, vy = float(vbox[i][0]), float(vbox[i][1])
        j = find(atk_out[i], vbox[i], vlabel)
        out_score = float(atk_out[i].scores[j]) if j >= 0 else 0.0
        rows.append(dict(frame=i, erased=int(out_score < ACTIVE), out_score=round(out_score, 3),
                         clean_heatmap_at_victim=at_victim(clean_hm.get(i), vx, vy),
                         attacked_heatmap_at_victim=at_victim(atk_hm.get(i), vx, vy),
                         global_heatmap_max=round(float(atk_hm[i].max()), 3) if atk_hm.get(i) is not None else None))
    stamp = timestamp()
    summ = dict(timestamp=stamp, scene=args.scene, victim=vid, vclass=v['vclass'],
                calibrated_orientation=list(orient), clean_k0_heatmap_at_victim=round(best_resp, 3), frames=rows,
                note='heatmap = JDT3D fresh-detection response; if attacked_heatmap_at_victim stays high on '
                     'erased frames, the independent signal survives and an intrinsic override is viable.')
    json.dump(summ, open(table_path('exp24_heatmap_probe', 'summary', stamp, 'json'), 'w'), indent=2)
    print(json.dumps(summ, indent=2))
    print(f"wrote {table_path('exp24_heatmap_probe', 'summary', stamp, 'json')}")


if __name__ == '__main__':
    main()
