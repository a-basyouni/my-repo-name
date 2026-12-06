"""Section 7: does the REAL 3D-TC2 (MotionNet + CMCS) flag OUR decoy on the dirty frames?

Our attack injects a KNOWN car-shaped decoy, so this is both a clean spoof-detection
validation (the spoofed box is known, no FP-label ambiguity) and metric (b): the decoy
detection rate. We run the real MotionNet checkpoint and a faithful CMCS box-check
distilled from 3D-TC2's TC2.py (plurality rule, same voxel/cat config).

Disclosed adaptations (vs published 3D-TC2):
  - cell filter uses OCCUPANCY (non-empty voxels), not ground-truth category cells (our
    decoy has no GT), per the methodology's realistic-detector recommendation.
  - the frontal position gate (X in [-8,8], Y in [8,30]) is widened to 360 deg so our
    all-around-the-ego decoys are evaluated; we also report the gated subset.

Run: conda activate reclat_tc2 && PYTHONPATH=/home/abdallah/code/3D-TC2 \
     python scripts/exp_47_cmcs_decoy.py --limit 3
"""
import sys, csv as _csv, json as _json, argparse
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
TC2 = '/home/abdallah/code/3D-TC2'
sys.path.insert(0, TC2)

import torch
from model import MotionNet                                   # noqa: E402
from data.data_utils import voxelize_occupy                   # noqa: E402
from TC2 import points_2D_in_box                              # noqa: E402
from nuscenes.utils.data_classes import Box                   # noqa: E402
from pyquaternion import Quaternion                           # noqa: E402
from reclat.data import SceneStream                           # noqa: E402
from reclat.paths import table_path, timestamp               # noqa: E402
from exp_26_temporal_detector import decoy_points, K, ATTACK_KEY, N_SWEEPS  # noqa: E402
import exp_26_temporal_detector as e26                        # noqa: E402

VOXEL = (0.25, 0.25, 0.4)
EXTENTS = np.array([[-32., 32.], [-32., 32.], [-3, 2]])
MINC = -128                                  # BEV min pixel coord (TC2: area 64m / 0.25 = 256, centered)
CAR_BOX = np.array([4.5, 1.9, 1.6])          # phantom decoy box (l? w? h); nuScenes Box wants wlh
MOTION_THR = 0.4                             # TC2 thresholds small motion to static
SKIP = 4                                     # MotionNet frame spacing (every 4th sweep = 0.2s), 5 past frames


def load_motionnet():
    m = MotionNet(out_seq_len=20, motion_category_num=2, height_feat_size=13)
    ck = torch.load(f'{TC2}/model.pth', map_location='cpu', weights_only=False)
    sd = {(k[7:] if k.startswith('module.') else k): v for k, v in ck['model_state_dict'].items()}
    m.load_state_dict(sd); m.eval()
    return m


def bev(points_xyz):
    """points_xyz: (N,>=3). Returns (256,256,13) occupancy voxel grid."""
    pts = points_xyz.T if points_xyz.shape[0] in (3, 4, 5) else points_xyz
    return voxelize_occupy(pts, voxel_size=VOXEL, extents=EXTENTS)


def cmcs_flag(model, bev_frames, decoy_box):
    """bev_frames: list of 5 (256,256,13) oldest-first. decoy_box: nuScenes Box in lidar frame.
    Returns (flagged: bool, counts: list[5], n_cells_in_box). Faithful CMCS, occupancy-masked."""
    bevs = torch.from_numpy(np.stack(bev_frames, 0)[None]).float()  # (1,5,256,256,13)
    with torch.no_grad():
        disp, cat, motion = model(bevs)
    disp = disp.cpu().numpy().transpose(0, 2, 3, 1)             # (20,256,256,2)
    for c in range(1, disp.shape[0]):
        disp[c] += disp[c - 1]                                  # adj-frame cumulative
    cat = np.squeeze(cat.cpu().numpy(), 0)                      # (5,256,256)
    motion_np = np.argmax(motion.cpu().numpy(), axis=1)         # (1,256,256)
    motion_mask = motion_np[0] == 0                             # static cells
    cat_arg = np.argmax(cat, axis=0)                            # (256,256) in 0..4
    non_empty = bev_frames[-1].sum(-1) > 0                      # occupancy (current frame), replaces GT
    cat_mask = (cat_arg == 0) & non_empty
    w = np.ones((256, 256), np.float32); w[motion_mask] = 0; w[cat_mask] = 0
    field = disp[-1] * w[..., None]                             # last-frame displacement, masked
    norm = np.linalg.norm(field, ord=2, axis=-1)
    field[norm <= MOTION_THR] = 0
    cat_pred = (cat_arg + 1) * non_empty                       # 1..5, 0 where empty (occupancy filter)
    idx_x, idx_y = np.meshgrid(np.arange(256), np.arange(256), indexing='ij')
    counts = []
    for k in range(5):                                         # cell categories 0..4 (0=bg)
        mp = cat_pred == (k + 1)
        if not mp.any():
            counts.append(0); continue
        X = (idx_x[mp] + MINC) * VOXEL[0] + field[:, :, 0][mp]  # motion-shifted cell x
        Y = (idx_y[mp] + MINC) * VOXEL[1] + field[:, :, 1][mp]
        Z = np.zeros(len(X))
        inside = points_2D_in_box(decoy_box, np.stack([X, Y, Z]))
        counts.append(int(np.sum(inside)))
    max_cat = int(np.argmax(counts)) if max(counts) > 0 else 0
    # CAR box -> box_cat_id 0 -> consistent iff plurality cell category == 1 (bus/car).
    flagged = not (max_cat == 1 and counts[1] > 0)
    return flagged, counts, int(sum(counts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--version', default='v1.0-trainval')
    ap.add_argument('--dataroot', default='/home/abdallah/data/nuscenes_trainval')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--mode', default='decoy', choices=['decoy', 'fp'])
    ap.add_argument('--max-range', type=float, default=50.0, help='fp mode: eval real cars within this range')
    args = ap.parse_args()

    victims = [r for r in _csv.DictReader(open(e26.DET_CSV)) if int(r['best_frames_below_active']) > 0]
    if args.limit:
        victims = victims[:args.limit]
    print(f'{len(victims)} erased victims', flush=True)

    from nuscenes.nuscenes import NuScenes
    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    names = [s['name'] for s in nusc.scene]
    model = load_motionnet()

    by_scene = {}
    for r in victims:
        by_scene.setdefault(r['scene'], []).append(r)

    def clean_bev(stream, k0):
        """5-frame occupancy BEV from the CLEAN clouds (no decoy), oldest-first."""
        fb = []
        for fi in [k0 - SKIP * i for i in range(5)][::-1]:
            pts = np.asarray(stream.load(fi))
            xyz = pts[:3].T if pts.shape[0] in (3, 4, 5) else pts[:, :3]
            fb.append(voxelize_occupy(np.hstack([xyz, np.zeros((len(xyz), 1))]),
                                      voxel_size=VOXEL, extents=EXTENTS))
        return fb

    if args.mode == 'fp':
        # FALSE-POSITIVE control: run the SAME occupancy-masked CMCS on REAL GT car boxes in
        # the clean clouds of the same scenes. The decoy is a car, so real cars are the
        # apples-to-apples control: a low flag rate here makes the 92.9% decoy rate discriminative.
        rows = []
        for scene in by_scene:
            stream = SceneStream(nusc, names.index(scene))
            keys = [i for i, f in enumerate(stream.frames) if f.is_key_frame and i >= N_SWEEPS]
            if ATTACK_KEY >= len(keys):
                continue
            k0 = keys[ATTACK_KEY]
            if k0 - SKIP * 4 < 0:
                continue
            frames_bev = clean_bev(stream, k0)
            _, boxes, _ = nusc.get_sample_data(stream.frames[k0].token)
            cars = [b for b in boxes if b.name == 'vehicle.car'
                    and np.hypot(b.center[0], b.center[1]) <= args.max_range]
            for b in cars:
                flagged, counts, ncell = cmcs_flag(model, frames_bev, b)
                try:
                    spd = float(np.linalg.norm(np.nan_to_num(nusc.box_velocity(b.token)[:2])))
                except Exception:
                    spd = float('nan')
                moving = (spd > 0.5) if spd == spd else None
                rows.append(dict(scene=scene, cx=round(float(b.center[0]), 1),
                                 cy=round(float(b.center[1]), 1), rng=round(float(np.hypot(*b.center[:2])), 1),
                                 speed=round(spd, 2) if spd == spd else None, moving=moving,
                                 flagged=flagged, cells=ncell))
            print(f"  {scene}: {len(cars)} real cars, "
                  f"{sum(r['flagged'] for r in rows if r['scene'] == scene)} flagged", flush=True)
        n = len(rows); nf = sum(r['flagged'] for r in rows)
        mov = [r for r in rows if r['moving'] is True]
        sta = [r for r in rows if r['moving'] is False]
        fr = lambda L: f"{sum(x['flagged'] for x in L)}/{len(L)} = {round(sum(x['flagged'] for x in L)/max(len(L),1),3)}"
        ts = timestamp()
        print('\n=== FALSE-POSITIVE (clean real cars, same CMCS) ===')
        print(f'real cars flagged (all):      {nf}/{n} = {round(nf / max(n, 1), 3)}')
        print(f'  moving (>0.5 m/s):          {fr(mov)}')
        print(f'  stationary (<=0.5 m/s):     {fr(sta)}')
        print(f'  (unknown velocity: {len([r for r in rows if r["moving"] is None])})')
        with open(table_path('exp47_cmcs_decoy', 'fp_cases', ts, 'csv'), 'w', newline='') as f:
            w = _csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        _json.dump(dict(timestamp=ts, n_cars=n, n_scenes=len(set(r['scene'] for r in rows)),
                        fp_rate=round(nf / max(n, 1), 3),
                        n_moving=len(mov), fp_rate_moving=round(sum(x['flagged'] for x in mov)/max(len(mov),1),3),
                        n_stationary=len(sta), fp_rate_stationary=round(sum(x['flagged'] for x in sta)/max(len(sta),1),3),
                        note='CMCS on clean real GT car boxes, same occupancy-masked pipeline. flagged=false positive. split by GT speed.'),
                   open(table_path('exp47_cmcs_decoy', 'fp_summary', ts, 'json'), 'w'), indent=2)
        return

    rows = []
    for scene, vrows in by_scene.items():
        stream = SceneStream(nusc, names.index(scene))
        keys = [i for i, f in enumerate(stream.frames) if f.is_key_frame and i >= N_SWEEPS]
        if ATTACK_KEY >= len(keys):
            continue
        k0 = keys[ATTACK_KEY]
        attacked = set(range(k0 - K, k0 + 1))
        frame_idx = [k0 - SKIP * i for i in range(5)][::-1]            # 5 frames, oldest first
        if frame_idx[0] < 0:
            continue
        for r in vrows:
            vid = r['victim']
            bd, ba = float(r['best_distance_m']), np.radians(float(r['best_angle_deg']))
            byaw = np.radians(float(r['best_yaw_deg']))
            # decoy centre in the k0 lidar frame. The CSV lacks victim xy, so (as in exp_26) anchor the
            # victim on the +x axis at its range and offset the decoy by (bd, ba); the decoy is really
            # injected at this centre and CMCS checks the box there, so the measurement is valid.
            vr = float(r['victim_range_m'])
            vxy = np.array([vr, 0.0, 0.0], np.float32)
            center_a = vxy + np.array([bd * np.cos(ba), bd * np.sin(ba), 0.0], np.float32)
            cx, cy = float(center_a[0]), float(center_a[1])
            frames_bev = []
            rng = e26.stable_rng(scene, vid)
            for fi in frame_idx:
                cloud = stream.load(fi)
                pts = np.asarray(cloud.points if hasattr(cloud, 'points') else cloud)
                xyz = pts[:3].T if pts.shape[0] in (3, 4, 5) else pts[:, :3]
                if fi in attacked:
                    dp = decoy_points(stream, cloud, center_a, byaw, k0, fi, rng)
                    if dp is not None and len(dp):
                        xyz = np.vstack([xyz, np.asarray(dp)[:, :3]])
                frames_bev.append(voxelize_occupy(np.hstack([xyz, np.zeros((len(xyz), 1))]),
                                                  voxel_size=VOXEL, extents=EXTENTS))
            dq = Quaternion(axis=[0, 0, 1], radians=byaw)
            decoy_box = Box(center=[cx, cy, 0.0], size=list(CAR_BOX[[1, 0, 2]]), orientation=dq, name='car')
            in_gate = (-8 <= cx <= 8) and (8 <= cy <= 30)
            flagged, counts, ncell = cmcs_flag(model, frames_bev, decoy_box)
            rows.append(dict(scene=scene, victim=vid, cx=round(cx, 1), cy=round(cy, 1),
                             in_frontal_gate=in_gate, decoy_flagged=flagged, cells_in_box=ncell,
                             cat_counts=counts))
            print(f"  {scene} {vid}: decoy@({cx:.1f},{cy:.1f}) gate={in_gate} "
                  f"FLAGGED={flagged} cells={ncell} counts={counts}", flush=True)

    n = len(rows); nf = sum(r['decoy_flagged'] for r in rows)
    ng = [r for r in rows if r['in_frontal_gate']]
    summ = dict(timestamp=timestamp(), n_victims=n, decoy_flag_rate=round(nf / max(n, 1), 3),
                n_in_frontal_gate=len(ng),
                gated_flag_rate=round(sum(r['decoy_flagged'] for r in ng) / max(len(ng), 1), 3),
                note='Real MotionNet + CMCS box-check on OUR known decoy. flagged=inconsistent (detected).')
    print('\n=== (b) DECOY DETECTION ===')
    print(f'decoy flagged (360 deg): {nf}/{n} = {summ["decoy_flag_rate"]}')
    print(f'in frontal gate: {len(ng)} | gated flag rate: {summ["gated_flag_rate"]}')
    if not args.limit:
        with open(table_path('exp47_cmcs_decoy', 'cases', summ['timestamp'], 'csv'), 'w', newline='') as f:
            w = _csv.DictWriter(f, fieldnames=[k for k in rows[0] if k != 'cat_counts']); w.writeheader()
            for r in rows:
                w.writerow({k: r[k] for k in r if k != 'cat_counts'})
        _json.dump(summ, open(table_path('exp47_cmcs_decoy', 'summary', summ['timestamp'], 'json'), 'w'), indent=2)


if __name__ == '__main__':
    main()
