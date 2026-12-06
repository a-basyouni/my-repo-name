"""Experiment 48: detect -> reset -> replay (the Section 7 "does detection help?" test).

Section 7/residual argues that a temporal detector flags the decoy in the DIRTY window
but the harm (an erased VRU) lands on the CLEAN follow frames. The sharper objection is:
the detector could RESET the tracker the moment it fires, pre-empting the residual. We
test exactly that pipeline here with the REAL 3D-TC2 detector (MotionNet + CMCS).

Per erased victim, after the attack corrupts the carried state, we replay the identical
clean follow frames under three arms and count how many follow frames the victim stays
erased (object-level: no box of its class scores >= 0.4 within 2 m of it):

  A  noDef        keep the attacked state, no reset         (baseline residual)
  D  detReset     reset at t_detect if 3D-TC2 fired         (realistic defense)
  C  oracleReset  reset at the follow start, always         (perfect detector = the
                  Table-4 reset arm; an upper bound on ANY detect-and-reset)

Two modes:
  --mode recorded  reuse the paper's exact erased victims + recorded placements
                   (results/tables/exp06.../victims_*.csv). No placement search.
                   Numbers drop straight into the paper. (PAPER-EXACT)
  --mode search    find victims + an erasing placement with a coarse grid per scene.
                   A standalone sanity run, victims differ from the paper's set.

The CMCS trigger is deliberately LENIENT (fires on any inconsistency, 360 deg, not only
3D-TC2's front-near gate), so the defense gets every benefit of the doubt; the in-gate
flag is recorded separately. Benign false-alarm cost is in exp_47.

Run (paper-exact, all 25 erased scenes):
  conda activate reclat && python scripts/exp_48_detect_reset_replay.py \
      --mode recorded --version v1.0-trainval --dataroot ~/data/nuscenes_trainval
Output: results/tables/exp48_detect_reset_replay/{victims,summary}_<ts>.{csv,json}
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from nuscenes.nuscenes import NuScenes

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
TC2 = '/home/abdallah/code/3D-TC2'
sys.path.insert(0, TC2)

from reclat.data import SceneStream, assemble  # noqa: E402
from reclat.jdt3d import TRACK_CLASSES, JDT3DTracker  # noqa: E402
from reclat.paths import table_path, timestamp  # noqa: E402
from reclat.raycast import SensorModel, cast_box, occlude, realistic_budget  # noqa: E402
from model import MotionNet  # noqa: E402
from data.data_utils import voxelize_occupy  # noqa: E402
from TC2 import points_2D_in_box  # noqa: E402
from nuscenes.utils.data_classes import Box  # noqa: E402
from pyquaternion import Quaternion  # noqa: E402

DATAROOT = '/home/abdallah/data/nuscenes'
EXP = 'exp48_detect_reset_replay'
REC_CSV = ROOT / 'results/tables/exp06_jdt3d_optimized_attack/victims_20261120_124924.csv'
SAME, ACTIVE = 2.0, 0.4
CAR = np.array([4.5, 1.9, 1.6])

# 3D-TC2 / MotionNet config (matches exp_47)
VOXEL = (0.25, 0.25, 0.4)
EXTENTS = np.array([[-32., 32.], [-32., 32.], [-3, 2]])
MINC = -128
MOTION_THR = 0.4
SKIP = 4            # MotionNet frame spacing (every 4th sweep), 5 past frames


def load_motionnet(device):
    m = MotionNet(out_seq_len=20, motion_category_num=2, height_feat_size=13)
    ck = torch.load(f'{TC2}/model.pth', map_location='cpu', weights_only=False)
    sd = {(k[7:] if k.startswith('module.') else k): v for k, v in ck['model_state_dict'].items()}
    m.load_state_dict(sd)
    m.to(device).eval()
    return m


def to_xyz(cloud):
    pts = np.asarray(cloud.points if hasattr(cloud, 'points') else cloud)
    return pts[:3].T if pts.shape[0] in (3, 4, 5) else pts[:, :3]


def bev_occ(xyz):
    return voxelize_occupy(np.hstack([xyz, np.zeros((len(xyz), 1), np.float32)]),
                           voxel_size=VOXEL, extents=EXTENTS)


def cmcs_flag(model, device, bev_frames, decoy_box):
    """bev_frames: 5 (256,256,13) occupancy grids oldest-first. Returns (flagged, n_cells)."""
    bevs = torch.from_numpy(np.stack(bev_frames, 0)[None]).float().to(device)
    with torch.no_grad():
        disp, cat, motion = model(bevs)
    disp = disp.cpu().numpy().transpose(0, 2, 3, 1)
    for c in range(1, disp.shape[0]):
        disp[c] += disp[c - 1]
    cat = np.squeeze(cat.cpu().numpy(), 0)
    motion_np = np.argmax(motion.cpu().numpy(), axis=1)
    motion_mask = motion_np[0] == 0
    cat_arg = np.argmax(cat, axis=0)
    non_empty = bev_frames[-1].sum(-1) > 0
    cat_mask = (cat_arg == 0) & non_empty
    w = np.ones((256, 256), np.float32)
    w[motion_mask] = 0
    w[cat_mask] = 0
    field = disp[-1] * w[..., None]
    norm = np.linalg.norm(field, ord=2, axis=-1)
    field[norm <= MOTION_THR] = 0
    cat_pred = (cat_arg + 1) * non_empty
    idx_x, idx_y = np.meshgrid(np.arange(256), np.arange(256), indexing='ij')
    counts = []
    for k in range(5):
        mp = cat_pred == (k + 1)
        if not mp.any():
            counts.append(0)
            continue
        X = (idx_x[mp] + MINC) * VOXEL[0] + field[:, :, 0][mp]
        Y = (idx_y[mp] + MINC) * VOXEL[1] + field[:, :, 1][mp]
        Z = np.zeros(len(X))
        counts.append(int(np.sum(points_2D_in_box(decoy_box, np.stack([X, Y, Z])))))
    max_cat = int(np.argmax(counts)) if max(counts) > 0 else 0
    flagged = not (max_cat == 1 and counts[1] > 0)
    return flagged, int(sum(counts))


def find(out, box, label):
    if not len(out.scores):
        return -1
    d = np.linalg.norm(out.boxes[:, :2] - box[:2], axis=1)
    d[out.labels != label] = 9e9
    k = int(d.argmin())
    return k if d[k] < SAME else -1


def inject_raycast(stream, clouds, center_a, yaw_a, anchor, attacked, rng):
    out, centers = dict(clouds), {}
    budget = realistic_budget(float(np.hypot(center_a[0], center_a[1])))
    for j in clouds:
        T = stream.transform(anchor, j)
        cj = (T[:3, :3] @ center_a + T[:3, 3]).astype(np.float32)
        centers[j] = cj
        if j in attacked:
            dyaw = np.arctan2(T[1, 0], T[0, 0])
            sensor = SensorModel.from_sweep(clouds[j])
            ph = cast_box(sensor, cj, CAR, yaw_a + dyaw, max_points=budget, rng=rng)
            out[j] = occlude(np.concatenate([clouds[j], ph]), ph, sensor.az_step)
    return out, centers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['recorded', 'search'], default='recorded')
    ap.add_argument('--scenes', nargs='+', default=None,
                    help='search mode: scenes to run. recorded mode: subset of CSV scenes (default all).')
    ap.add_argument('--K', type=int, default=10)
    ap.add_argument('--attack-key', type=int, default=16)
    ap.add_argument('--after', type=int, default=6)
    ap.add_argument('--victims-per-scene', type=int, default=6)   # search mode only
    ap.add_argument('--distances', type=float, nargs='+', default=[0.0, 1.5, 3.0])
    ap.add_argument('--angles', type=int, default=4)
    ap.add_argument('--yaws', type=int, default=1)
    ap.add_argument('--placements-csv', default=str(REC_CSV))
    ap.add_argument('--dataroot', default=DATAROOT)
    ap.add_argument('--version', default='v1.0-mini')
    args = ap.parse_args()
    keep = {'motorcycle', 'bicycle'}

    # recorded placements, grouped by scene
    rec = defaultdict(list)
    if args.mode == 'recorded':
        for r in csv.DictReader(open(args.placements_csv)):
            if int(r['best_frames_below_active']) > 0:
                rec[r['scene']].append(r)
        scene_list = args.scenes if args.scenes else sorted(rec)
    else:
        scene_list = args.scenes or ['scene-0969', 'scene-0100', 'scene-0629']

    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    names = [s['name'] for s in nusc.scene]
    trk = JDT3DTracker()
    mnet = load_motionnet(trk.device)
    rng = np.random.default_rng(0)
    stamp, rows = timestamp(), []

    placements = []
    for dist in args.distances:
        bearings = [0.0] if dist == 0 else [2 * np.pi * k / args.angles for k in range(args.angles)]
        for ang in bearings:
            for yn in range(args.yaws):
                placements.append((dist, ang, np.pi * yn / max(args.yaws, 1)))

    for scene in scene_list:
        stream = SceneStream(nusc, names.index(scene))
        keys = [i for i, f in enumerate(stream.frames) if f.is_key_frame and i >= trk.n_sweeps]
        a = args.attack_key
        if a + 2 + args.after >= len(keys):
            print(f"{scene}: too few key frames, skip", flush=True)
            continue
        clouds = {j: stream.load(j) for j in range(len(stream))}
        k0 = keys[a]
        attacked = range(k0 - args.K, k0)
        dirty = [i for i in keys if any(j in attacked for j in range(i - trk.n_sweeps, i + 1))]
        follow = [i for i in keys if i > dirty[-1]][:args.after]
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
        before, clean = {}, {}
        for i in keys:
            before[i] = trk.get_state()
            clean[i] = step(clouds, i, True)
        c0 = clean[k0]

        def erased_on_follow(vbox, vlabel, vscore):
            below = lost = 0
            for i in follow:
                out = step(clouds, i, True)
                j = find(out, vbox[i], vlabel)
                s = float(out.scores[j]) if j >= 0 else 0.0
                lost += int(j < 0)
                below += int(s < ACTIVE <= vscore[i])
            return below, lost

        def run_dirty(atk_clouds, reset_at=None):
            trk.set_state(before[dirty[0]])
            for i in dirty:
                step(atk_clouds, i, False)
                if reset_at is not None and i == reset_at:
                    trk.reset()

        def evaluate(vid, vlabel, vbox, vscore, mean_score, center_a, yaw):
            atk_clouds, centers = inject_raycast(stream, clouds, center_a.astype(np.float32),
                                                 yaw, k0, attacked, rng)
            # 3D-TC2 detection pass over the dirty key frames
            t_detect, t_detect_gate = None, None
            for i in dirty:
                hist = [i - SKIP * t for t in range(5)][::-1]
                if hist[0] < 0:
                    continue
                frames_bev = [bev_occ(to_xyz(atk_clouds[fi] if fi in attacked else clouds[fi]))
                              for fi in hist]
                ci = centers[i]
                T = stream.transform(k0, i)
                dyaw = np.arctan2(T[1, 0], T[0, 0])
                dq = Quaternion(axis=[0, 0, 1], radians=float(yaw + dyaw))
                decoy_box = Box(center=[float(ci[0]), float(ci[1]), 0.0],
                                size=list(CAR[[1, 0, 2]]), orientation=dq, name='car')
                flagged, _ = cmcs_flag(mnet, trk.device, frames_bev, decoy_box)
                in_gate = (-8 <= ci[0] <= 8) and (8 <= ci[1] <= 30)
                if flagged and t_detect is None:
                    t_detect = i
                if flagged and in_gate and t_detect_gate is None:
                    t_detect_gate = i
            detected = t_detect is not None

            run_dirty(atk_clouds)
            belowA, lostA = erased_on_follow(vbox, vlabel, vscore)
            run_dirty(atk_clouds, reset_at=t_detect)
            belowD, lostD = erased_on_follow(vbox, vlabel, vscore)
            run_dirty(atk_clouds, reset_at=dirty[-1])
            belowC, lostC = erased_on_follow(vbox, vlabel, vscore)

            rows.append(dict(scene=scene, victim=vid, victim_class=TRACK_CLASSES[vlabel],
                             clean_score=round(mean_score, 3), range_m=round(float(np.hypot(*vbox[k0][:2])), 1),
                             decoy_cx=round(float(center_a[0]), 1), decoy_cy=round(float(center_a[1]), 1),
                             detected=detected, detected_in_gate=t_detect_gate is not None,
                             t_detect_rel=(dirty.index(t_detect) - len(dirty) + 1) if detected else None,
                             noDef_below=belowA, noDef_lost=lostA,
                             detReset_below=belowD, detReset_lost=lostD,
                             oracleReset_below=belowC, oracleReset_lost=lostC))
            print(f"{scene} {TRACK_CLASSES[vlabel]:10s} {vid:>8} conf {mean_score:.2f} | "
                  f"det={detected}(gate={t_detect_gate is not None}) | "
                  f"A {belowA}  D {belowD}  C {belowC}", flush=True)

        if args.mode == 'recorded':
            for r in rec.get(scene, []):
                vid = r['victim']
                if vid not in c0.ids:
                    print(f"{scene} {vid}: recorded victim not in clean k0 output, skip", flush=True)
                    continue
                vlabel = int(c0.labels[c0.ids.index(vid)])
                vbox = {i: clean[i].boxes[clean[i].ids.index(vid)] for i in keys if vid in clean[i].ids}
                if any(i not in vbox for i in follow):
                    print(f"{scene} {vid}: victim not tracked across follow, skip", flush=True)
                    continue
                vscore = {i: float(clean[i].scores[clean[i].ids.index(vid)]) for i in follow}
                mean_score = float(np.mean([vscore[i] for i in follow]))
                bd, ba, byaw = (float(r['best_distance_m']), np.radians(float(r['best_angle_deg'])),
                                np.radians(float(r['best_yaw_deg'])))
                center_a = vbox[k0][:3] + np.array([bd * np.cos(ba), bd * np.sin(ba), 0.0])
                evaluate(vid, vlabel, vbox, vscore, mean_score, center_a, byaw)
        else:
            cands = []
            for k in range(len(c0.scores)):
                if np.hypot(*c0.boxes[k, :2]) > 50 or TRACK_CLASSES[int(c0.labels[k])] not in keep:
                    continue
                if any(c0.ids[k] not in clean[i].ids for i in follow):
                    continue
                mean_s = float(np.mean([clean[i].scores[clean[i].ids.index(c0.ids[k])] for i in follow]))
                cands.append((mean_s, k))
            if not cands:
                continue
            cands.sort()
            sel = np.unique(np.linspace(0, len(cands) - 1,
                                        min(args.victims_per_scene, len(cands))).round().astype(int))
            for mean_score, k in [cands[i] for i in sel]:
                vid, vlabel = c0.ids[k], int(c0.labels[k])
                vbox = {i: clean[i].boxes[clean[i].ids.index(vid)] for i in keys if vid in clean[i].ids}
                vscore = {i: float(clean[i].scores[clean[i].ids.index(vid)]) for i in follow}
                if any(i not in vbox for i in follow):
                    continue
                best = None
                for dist, ang, yaw in placements:
                    center_a = vbox[k0][:3] + np.array([dist * np.cos(ang), dist * np.sin(ang), 0.0])
                    atk_clouds, _ = inject_raycast(stream, clouds, center_a.astype(np.float32),
                                                   yaw, k0, attacked, rng)
                    run_dirty(atk_clouds)
                    belowA, _ = erased_on_follow(vbox, vlabel, vscore)
                    if best is None or belowA > best[0]:
                        best = (belowA, center_a, yaw)
                belowA, center_a, yaw = best
                if belowA == 0:
                    continue
                evaluate(vid, vlabel, vbox, vscore, mean_score, center_a, yaw)

    if rows:
        with open(table_path(EXP, 'victims', stamp, 'csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    n = len(rows)
    agg = dict(mode=args.mode, n=n,
               detection_coverage=round(sum(r['detected'] for r in rows) / max(n, 1), 3),
               detection_coverage_in_gate=round(sum(r['detected_in_gate'] for r in rows) / max(n, 1), 3),
               mean_noDef=round(float(np.mean([r['noDef_below'] for r in rows])), 2) if n else 0,
               mean_detReset=round(float(np.mean([r['detReset_below'] for r in rows])), 2) if n else 0,
               mean_oracleReset=round(float(np.mean([r['oracleReset_below'] for r in rows])), 2) if n else 0,
               erased_noDef=sum(r['noDef_below'] > 0 for r in rows),
               erased_detReset=sum(r['detReset_below'] > 0 for r in rows),
               erased_oracleReset=sum(r['oracleReset_below'] > 0 for r in rows),
               recovered_by_detReset=sum(r['noDef_below'] > 0 and r['detReset_below'] == 0 for r in rows),
               recovered_by_oracleReset=sum(r['noDef_below'] > 0 and r['oracleReset_below'] == 0 for r in rows))
    json.dump(dict(timestamp=stamp, scenes=scene_list, **agg),
              open(table_path(EXP, 'summary', stamp, 'json'), 'w'), indent=2)
    print('\nsummary:', json.dumps(agg, indent=1))
    if n:
        print(f"wrote {table_path(EXP, 'summary', stamp, 'json').parent}/*_{stamp}")


if __name__ == '__main__':
    main()
