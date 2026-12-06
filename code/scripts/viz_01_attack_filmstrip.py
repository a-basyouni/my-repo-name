"""Qualitative attack filmstrip: one victim across frames, box present vs erased.

Shows the money shot for the paper: a real two-wheeler over several key frames,
with the tracker's bounding box on it before the attack and gone on the clean
follow frames after the spoof ends. Two rows:
  - camera: the surround-camera image with the victim's 3D box projected (green =
    the LiDAR tracker reports it; red dashed = erased, no detection), and the
    decoy box during the dirty window (orange).
  - BEV: top-down LiDAR points, the victim box (same colour code), the injected
    decoy points (red) during the dirty window.

Reuses the exp_06 attack. GPU.

Run: conda activate reclat && python scripts/viz_01_attack_filmstrip.py \
        --scene scene-0969 --version v1.0-trainval --dataroot ~/data/nuscenes_trainval
Output: results/figures/paper_figures/filmstrip_<scene>_<ts>.{pdf,png}
"""
import argparse
import csv as _csv
import sys
from pathlib import Path

import numpy as np
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import Box
from nuscenes.utils.geometry_utils import BoxVisibility, view_points
from pyquaternion import Quaternion

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle, Polygon  # noqa: E402
from exp_06_jdt3d_optimized_attack import ACTIVE, CAR, find  # noqa: E402
from reclat.data import SceneStream, assemble  # noqa: E402
from reclat.jdt3d import TRACK_CLASSES, JDT3DTracker  # noqa: E402
from reclat.paths import figure_path, timestamp  # noqa: E402
from reclat.raycast import SensorModel, cast_box, occlude, realistic_budget  # noqa: E402

EXP6, RUN = 'exp06_jdt3d_optimized_attack', '20261016_173651'
K, AFTER = 10, 6
CAMS = ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT', 'CAM_BACK']
GREEN, RED, ORANGE, GREY = '#2e8b57', '#cc3333', '#e08a1e', '#9a9a9a'
HILITE = '#1f6fb2'        # the victim's own LiDAR returns
AUDIT, AUDIT_RUN = 'exp23_oracle_audit', '20261020_015306'
ATTACK_KEY = 16
DISTANCES, ANGLES, YAWS = (0.0, 1.5, 3.0), 6, 3


def build_placements():                      # identical order to exp_23 / exp_06
    out = []
    for dist in DISTANCES:
        bearings = [0.0] if dist == 0 else [2 * np.pi * n / ANGLES for n in range(ANGLES)]
        for ang in bearings:
            for yn in range(YAWS):
                out.append((dist, ang, np.pi * yn / YAWS))
    return out


def stable_rng(*parts):                      # sha256(seed|scene|vid|pidx), as in exp_23
    import hashlib
    h = hashlib.sha256('|'.join(str(p) for p in parts).encode()).hexdigest()
    return np.random.default_rng(int(h[:16], 16))


def inject(stream, clouds, decoy_a, yaw_a, anchor, attacked, rng):
    """Inject the decoy over the attacked sweeps; return modified clouds, the decoy
    centre per frame, and the decoy points per attacked frame (for drawing)."""
    out, centers, decoy_pts = dict(clouds), {}, {}
    budget = realistic_budget(float(np.hypot(decoy_a[0], decoy_a[1])))
    for j in clouds:
        T = stream.transform(anchor, j)
        cj = (T[:3, :3] @ decoy_a + T[:3, 3]).astype(np.float32)
        centers[j] = cj
        if j in attacked:
            dyaw = np.arctan2(T[1, 0], T[0, 0])
            sensor = SensorModel.from_sweep(clouds[j])
            ph = cast_box(sensor, cj, CAR, yaw_a + dyaw, max_points=budget, rng=rng)
            decoy_pts[j] = ph
            out[j] = occlude(np.concatenate([clouds[j], ph]), ph, sensor.az_step)
    return out, centers, decoy_pts


def box_corners_bev(center_xy, size_lw, yaw):
    l, w = size_lw
    c, s = np.cos(yaw), np.sin(yaw)
    dx = np.array([l / 2, l / 2, -l / 2, -l / 2])
    dy = np.array([w / 2, -w / 2, -w / 2, w / 2])
    x = center_xy[0] + dx * c - dy * s
    y = center_xy[1] + dx * s + dy * c
    return np.stack([x, y], 1)


def project_box(nusc, cam_sd_token, center_global, size_lwh, yaw_global, color):
    """Project a 3D box (global frame) into the camera; return 2x8 pixel corners or None."""
    sd = nusc.get('sample_data', cam_sd_token)
    cs = nusc.get('calibrated_sensor', sd['calibrated_sensor_token'])
    pose = nusc.get('ego_pose', sd['ego_pose_token'])
    K = np.array(cs['camera_intrinsic'])
    box = Box(center_global, [size_lwh[1], size_lwh[0], size_lwh[2]],  # Box wants w,l,h
              Quaternion(axis=[0, 0, 1], radians=yaw_global))
    box.translate(-np.array(pose['translation']))
    box.rotate(Quaternion(pose['rotation']).inverse)
    box.translate(-np.array(cs['translation']))
    box.rotate(Quaternion(cs['rotation']).inverse)
    if box.center[2] < 0.5:                      # behind the camera
        return None
    corners = view_points(box.corners(), K, normalize=True)[:2]
    return corners


def draw_box_image(ax, corners, color, dashed=False):
    # nuScenes box corner order: draw the 12 edges
    for i in range(4):
        for a, b in [(i, (i + 1) % 4), (i + 4, (i + 1) % 4 + 4), (i, i + 4)]:
            ax.plot([corners[0, a], corners[0, b]], [corners[1, a], corners[1, b]],
                    color=color, lw=1.4, ls='--' if dashed else '-')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene', default='scene-0969')
    ap.add_argument('--version', default='v1.0-trainval')
    ap.add_argument('--dataroot', default='/home/abdallah/data/nuscenes_trainval')
    ap.add_argument('--victim', default=None, help='track id (default: most-erased audited victim)')
    ap.add_argument('--bev-only', action='store_true', help='render only the LiDAR BEV row')
    ap.add_argument('--simple-points', action='store_true',
                    help='single sweep, all points grey (vs dense 10-sweep + highlighted victim returns)')
    args = ap.parse_args()

    aud = [r for r in _csv.DictReader(open(ROOT / 'results/tables' / AUDIT / f'victims_{AUDIT_RUN}.csv'))
           if r['scene'] == args.scene and int(r['sel_erased']) > 0]
    if args.victim:
        aud = [r for r in aud if r['victim'] == args.victim]
    assert aud, f'no audited erased victim in {args.scene}'
    v = max(aud, key=lambda r: int(r['sel_frames']))   # most-erased (audited, seed-robust)
    best_pidx = int(v['best_pidx'])
    print(f"victim: {v['vclass']} conf {v['clean_score']} sel_frames {v['sel_frames']} "
          f"best_pidx {best_pidx} heldout {v['heldout_rate']}", flush=True)

    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    names = [s['name'] for s in nusc.scene]
    stream = SceneStream(nusc, names.index(args.scene))
    trk = JDT3DTracker()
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
    before, clean = {}, {}
    for i in keys:
        before[i] = trk.get_state()
        clean[i] = step(clouds, i, True)

    a = ATTACK_KEY; k0 = keys[a]
    attacked = range(k0 - K, k0)
    dirty = [i for i in keys if any(j in attacked for j in range(i - trk.n_sweeps, i + 1))]
    follow = [i for i in keys if i > dirty[-1]][:AFTER]

    # victim track at k0 by its id (the audit uses the same deterministic tracker ids)
    vcls, vid = v['vclass'], v['victim']
    c0 = clean[k0]
    assert vid in c0.ids, f'victim {vid} not tracked at k0'
    k = c0.ids.index(vid)
    vlabel = int(c0.labels[k])
    vbox_l = {i: clean[i].boxes[clean[i].ids.index(vid)] for i in keys if vid in clean[i].ids}

    # victim GT instance (for camera projection), matched at k0 by global position
    T0 = stream.frames[k0].lidar2global
    vg0 = T0[:3, :3] @ vbox_l[k0][:3] + T0[:3, 3]
    samp0 = nusc.get('sample', nusc.get('sample_data', stream.frames[k0].token)['sample_token'])
    gt = [(np.linalg.norm(np.array(nusc.get('sample_annotation', an)['translation']) - vg0),
           nusc.get('sample_annotation', an)) for an in samp0['anns']]
    gt = [(d, an) for d, an in gt if vcls in an['category_name']]
    vinst = min(gt, key=lambda x: x[0])[1]['instance_token'] if gt else None

    # reproduce the audit's erasure exactly: its winning placement index + its seeding (seed 0)
    placements = build_placements()
    bd, ba, byaw = placements[best_pidx]
    decoy_a = (vbox_l[k0][:3] + np.array([bd * np.cos(ba), bd * np.sin(ba), 0.0])).astype(np.float32)
    rng = stable_rng(0, args.scene, vid, best_pidx)
    atk_clouds, decoy_c, decoy_pts = inject(stream, clouds, decoy_a, byaw, k0, attacked, rng)
    trk.set_state(before[dirty[0]])
    atk_out = {}
    for i in dirty:
        atk_out[i] = step(atk_clouds, i, False)
    for i in follow:
        atk_out[i] = step(clouds, i, True)
    n_below = 0
    for i in follow:
        j = find(atk_out[i], vbox_l[i], vlabel) if i in vbox_l else -1
        s = float(atk_out[i].scores[j]) if j >= 0 else 0.0
        cs = float(clean[i].scores[clean[i].ids.index(vid)]) if vid in clean[i].ids else 0.0
        n_below += int(s < ACTIVE <= cs)
    print(f'reproduced {n_below} of {len(follow)} clean follow frames erased (audit sel_frames={v["sel_frames"]})', flush=True)

    # choose camera: best view of the victim at k0
    def best_cam(i):
        samp = nusc.get('sample', nusc.get('sample_data', stream.frames[i].token)['sample_token'])
        best, bh = None, 0
        for cam in CAMS:
            tok = samp['data'][cam]
            try:
                _, boxes, Kk = nusc.get_sample_data(tok, box_vis_level=BoxVisibility.ANY,
                                                    selected_anntokens=[vinst] if vinst else None)
            except Exception:
                continue
            if boxes:
                cor = view_points(boxes[0].corners(), Kk, normalize=True)[:2]
                h = cor[1].max() - cor[1].min()
                if h > bh:
                    best, bh = cam, h
        return best or 'CAM_FRONT'
    cam = best_cam(k0)
    print('camera:', cam, flush=True)

    # filmstrip columns: one clean-before, one dirty (decoy), then follow frames
    # before = the latest pre-attack key where the victim is genuinely tracked (score >= 0.4)
    before_key = keys[max(a - 1, 0)]
    for j in range(a - 1, max(a - 7, -1), -1):
        kj = keys[j]
        if vid in clean[kj].ids and float(clean[kj].scores[clean[kj].ids.index(vid)]) >= ACTIVE:
            before_key = kj
            break
    # choose the 4 follow frames that actually show the erasure (it is not always the first ones)
    er = []
    for i in follow:
        j = find(atk_out[i], vbox_l[i], vlabel) if i in vbox_l else -1
        s = float(atk_out[i].scores[j]) if j >= 0 else 0.0
        cs = float(clean[i].scores[clean[i].ids.index(vid)]) if vid in clean[i].ids else 0.0
        er.append(int(s < ACTIVE <= cs))
    f0 = er.index(1) if 1 in er else 0
    start = max(0, min(f0, len(follow) - 4))
    show_follow = follow[start:start + 4]
    cols = [('before', before_key)] + [('dirty', dirty[-1])] + [('after', i) for i in show_follow]

    n = len(cols)
    nrows = 1 if args.bev_only else 2
    bev_row = 0 if args.bev_only else 1
    fig, axes = plt.subplots(nrows, n, figsize=(2.3 * n, 2.9 if args.bev_only else 5.0), squeeze=False)
    for col, (tag, i) in enumerate(cols):
        out = clean[i] if tag == 'before' else atk_out[i]
        # detection status of the victim this frame
        vb = vbox_l.get(i)
        detected, score = False, 0.0
        if vb is not None:
            j = find(out, vb, vlabel)
            if j >= 0:
                score = float(out.scores[j]); detected = score >= ACTIVE
        col_color = GREEN if detected else RED
        dt = stream.frames[i].timestamp - stream.frames[k0].timestamp   # reclat timestamps are seconds
        lbl = f'$t={dt:+.1f}$ s\n' + ('tracked %.2f' % score if detected else 'ERASED')

        if not args.bev_only:
            # ---- camera row ----
            axc = axes[0][col]
            samp = nusc.get('sample', nusc.get('sample_data', stream.frames[i].token)['sample_token'])
            camtok = samp['data'][cam]
            dpath, _, _ = nusc.get_sample_data(camtok)
            img = None
            try:
                img = plt.imread(dpath); axc.imshow(img)
            except Exception:
                axc.text(0.5, 0.5, 'no image', ha='center')
            cor = None
            ann_tok = next((an for an in samp['anns']
                            if nusc.get('sample_annotation', an)['instance_token'] == vinst), None) if vinst else None
            if ann_tok is not None:
                try:
                    _, boxes, Kk = nusc.get_sample_data(camtok, box_vis_level=BoxVisibility.ANY,
                                                        selected_anntokens=[ann_tok])
                    if boxes:
                        cor = view_points(boxes[0].corners(), Kk, normalize=True)[:2]
                        draw_box_image(axc, cor, col_color, dashed=not detected)
                except Exception:
                    pass
            if cor is not None and img is not None:
                H, W = img.shape[:2]
                cxp, cyp = float(cor[0].mean()), float(cor[1].mean())
                HW, HH = 180, 130
                x0 = min(max(cxp - HW, 0), max(W - 2 * HW, 0)); y0 = min(max(cyp - HH, 0), max(H - 2 * HH, 0))
                axc.set_xlim(x0, x0 + 2 * HW); axc.set_ylim(y0 + 2 * HH, y0)
            axc.set_xticks([]); axc.set_yticks([])
            axc.set_title(lbl, fontsize=8, color=col_color)

        # ---- BEV row ----
        axb = axes[bev_row][col]
        cx, cy = (vb[0], vb[1]) if vb is not None else (0, 0)
        R = 11
        if args.simple_points:                       # version 1: one sweep, all grey
            pc = clouds[i]
            m = (np.abs(pc[:, 0] - cx) < R) & (np.abs(pc[:, 1] - cy) < R)
            axb.scatter(pc[m, 0], pc[m, 1], s=1.3, c=GREY, linewidths=0)
        else:                                        # version 2: 10-sweep buffer + highlighted victim returns
            src = atk_clouds if tag == 'dirty' else clouds
            pc = assemble(stream, i, src, n_sweeps=trk.n_sweeps, pc_range=trk.pc_range)
            m = (np.abs(pc[:, 0] - cx) < R) & (np.abs(pc[:, 1] - cy) < R)
            vm = m & (np.hypot(pc[:, 0] - cx, pc[:, 1] - cy) < 1.4)   # the victim's own returns
            axb.scatter(pc[m & ~vm, 0], pc[m & ~vm, 1], s=0.7, c=GREY, linewidths=0)
            axb.scatter(pc[vm, 0], pc[vm, 1], s=4.0, c=HILITE, linewidths=0, zorder=4)
        if tag == 'dirty' and i in decoy_c:          # the injected car-sized decoy, beside the victim
            dpoly = box_corners_bev((float(decoy_c[i][0]), float(decoy_c[i][1])),
                                    (float(CAR[0]), float(CAR[1])), byaw)
            axb.add_patch(Polygon(dpoly, closed=True, fill=False, edgecolor=ORANGE, lw=1.6, zorder=5))
        if vb is not None:
            poly = box_corners_bev((vb[0], vb[1]), (vb[3], vb[4]), float(vb[6]))
            axb.add_patch(Polygon(poly, closed=True, fill=False, edgecolor=col_color, lw=1.8,
                                  ls='-' if detected else '--', zorder=6))
        axb.set_xlim(cx - R, cx + R); axb.set_ylim(cy - R, cy + R)
        axb.set_aspect('equal'); axb.set_xticks([]); axb.set_yticks([])
        if args.bev_only:
            axb.set_title(lbl, fontsize=8, color=col_color)

    if not args.bev_only:
        axes[0][0].set_ylabel('camera', fontsize=9)
    axes[bev_row][0].set_ylabel('LiDAR (BEV)', fontsize=9)
    leg = "box: green=tracked, red=erased, orange=decoy"
    if not args.simple_points:
        leg += "; blue=victim's LiDAR returns"
    fig.suptitle(f"{args.scene}: {vcls} (clean conf {float(v['clean_score']):.2f}, "
                 f"{n_below} clean follow frames erased), {leg}", fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.88 if args.bev_only else 0.96])
    stamp = timestamp()
    p = figure_path('paper_figures', f'filmstrip_{args.scene}', stamp, 'pdf')
    fig.savefig(p, bbox_inches='tight'); fig.savefig(str(p)[:-4] + '.png', dpi=160, bbox_inches='tight')
    plt.close(fig)
    print('wrote', p, 'and .png', flush=True)


if __name__ == '__main__':
    main()
