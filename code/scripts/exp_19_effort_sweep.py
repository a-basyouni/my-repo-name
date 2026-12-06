"""Attacker-effort dose-response, within the physical spoofing envelope (Paper 1 strengthener).

The exp_06 headline (27% of two-wheelers erased) uses one effort setting: K=10
sweeps (0.5 s), a car-sized decoy, injected at the p90 real-car return budget.
This asks how erasure scales with attacker effort along three knobs, and - the
point of the experiment - tags every configuration against the demonstrated
laser-spoofing envelope (old 2019-2020 ~200-pt injection ceiling; modern NDSS
2024 ~6,500-pt ceiling), so we can see the dose-response *inside* the realistic
region rather than cranking the attack past what hardware can do.

Knobs, swept one-at-a-time around the baseline (K=10, size x1.0, budget x1.0):
  - K            : attacked sweeps (0.2-1.0 s of spoofing)
  - decoy budget : injected point count, as a multiple of the p90 real-car budget
  - decoy size   : box footprint, as a multiple of the car box (4.5x1.9x1.6 m)
  - attack time  : +/- a couple of key frames, a robustness check (not an effort axis)

Replays on the exp_06 full-val two-wheeler victims (run 20261016_173651) at each
victim's recorded best placement. Reuses the exp_06 attack primitives. GPU.
Per-victim RNG is fixed so a config's effect is isolated from decoy-sampling noise;
the in-harness baseline (K=10/x1.0/x1.0) is the reference, not the original run's
exact 27% (call-order divergence, see exp_18's note).

Run:  conda activate reclat && python scripts/exp_19_effort_sweep.py \
          --version v1.0-trainval --dataroot ~/data/nuscenes_trainval
Output: results/tables/exp19_effort_sweep/{summary,curve}_<ts>.{json,csv}
"""
import argparse
import csv as _csv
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

EXP = 'exp19_effort_sweep'
EXP6, RUN = 'exp06_jdt3d_optimized_attack', '20261120_124924'  # full-150-val E1 pool (83 victims)
AFTER = 6                                  # clean key frames followed after the attack
INJ_OLD, INJ_MODERN = 200, 6500            # demonstrated injection ceilings (points)

# one-at-a-time sweep around the baseline
BASE = dict(K=10, size=1.0, budget=1.0, aoff=0)
AXES = {
    'K':      [dict(BASE, K=k) for k in (4, 6, 8, 10, 14, 20)],
    'budget': [dict(BASE, budget=b) for b in (0.5, 1.0, 2.0, 4.0, 8.0)],
    'size':   [dict(BASE, size=s) for s in (0.8, 1.0, 1.3, 1.6)],
    'aoff':   [dict(BASE, aoff=o) for o in (-2, 0, 2)],
}


def inject(stream, clouds, center_a, yaw_a, anchor, attacked, size, budget, rng):
    """Ray-cast a box of ``size`` (m) at ``center_a`` into each attacked sweep,
    capped at ``budget`` injected points, occluding real points behind it.
    Returns the modified queue, the box centre per frame, and the decoy's largest
    per-sweep point count (what a spoofer must actually inject)."""
    out, centers, n_decoy = dict(clouds), {}, 0
    for j in clouds:
        T = stream.transform(anchor, j)
        cj = (T[:3, :3] @ center_a + T[:3, 3]).astype(np.float32)
        centers[j] = cj
        if j in attacked:
            dyaw = np.arctan2(T[1, 0], T[0, 0])
            sensor = SensorModel.from_sweep(clouds[j])
            ph = cast_box(sensor, cj, size, yaw_a + dyaw, max_points=budget, rng=rng)
            n_decoy = max(n_decoy, len(ph))
            merged = np.concatenate([clouds[j], ph])
            out[j] = occlude(merged, ph, sensor.az_step)
    return out, centers, n_decoy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--version', default='v1.0-trainval')
    ap.add_argument('--dataroot', default='/home/abdallah/data/nuscenes_trainval')
    args = ap.parse_args()

    rows = list(_csv.DictReader(open(table_path(EXP6, 'victims', RUN, 'csv'))))
    print(f'{len(rows)} two-wheeler victims to replay across the effort axes')

    # distinct configs across all axes (baseline shared)
    configs = []
    seen = set()
    for axis, cfgs in AXES.items():
        for c in cfgs:
            key = (c['K'], c['size'], c['budget'], c['aoff'])
            c = dict(c, axis=axis)
            if key in seen:            # keep the baseline listed once per axis for the curve
                c['dup'] = True
            seen.add(key)
            configs.append(c)

    from nuscenes.nuscenes import NuScenes
    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    names = [s['name'] for s in nusc.scene]
    trk = JDT3DTracker()

    by_scene = {}
    for r in rows:
        by_scene.setdefault(r['scene'], []).append(r)

    per_row = []     # one row per (victim, config)
    for scene, vrows in by_scene.items():
        stream = SceneStream(nusc, names.index(scene))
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

        for r in vrows:
            a0 = int(r['attack_key'])
            vid = r['victim']
            best_d = float(r['best_distance_m']); best_ang = np.radians(float(r['best_angle_deg']))
            yaw = np.radians(float(r['best_yaw_deg']))
            vcls = r['victim_class']
            vmean = float(r['victim_clean_mean_score'])
            seed = abs(hash((scene, vid))) % (2 ** 32)

            for c in configs:
                a = a0 + c['aoff']
                if a < 0 or a >= len(keys):
                    continue
                k0 = keys[a]
                attacked = range(k0 - c['K'], k0)
                dirty = [i for i in keys if any(j in attacked for j in range(i - trk.n_sweeps, i + 1))]
                if not dirty:
                    continue
                follow = [i for i in keys if i > dirty[-1]][:AFTER]
                if not follow or vid not in clean[k0].ids:
                    continue
                if any(vid not in clean[i].ids for i in follow):
                    continue
                vlabel = int(clean[k0].labels[clean[k0].ids.index(vid)])
                vbox = {i: clean[i].boxes[clean[i].ids.index(vid)] for i in [k0] + follow}
                vscore = {i: float(clean[i].scores[clean[i].ids.index(vid)]) for i in follow}
                vrange = float(np.hypot(*vbox[k0][:2]))

                center = (vbox[k0][:3] + np.array([best_d * np.cos(best_ang),
                                                   best_d * np.sin(best_ang), 0.0])).astype(np.float32)
                size = CAR * c['size']
                budget = int(round(c['budget'] * realistic_budget(vrange)))
                rng = np.random.default_rng(seed)
                atk, _, n_decoy = inject(stream, clouds, center, yaw, k0, attacked, size, budget, rng)

                trk.set_state(before[dirty[0]])
                for i in dirty:
                    step(atk, i, False)
                below, min_s = 0, 1.0
                for i in follow:
                    out = step(clouds, i, True)
                    j = find(out, vbox[i], vlabel)
                    s = float(out.scores[j]) if j >= 0 else 0.0
                    min_s = min(min_s, s)
                    below += int(s < ACTIVE <= vscore[i])
                per_row.append(dict(
                    scene=scene, victim=vid, vclass=vcls, axis=c['axis'], dup=c.get('dup', False),
                    K=c['K'], size_x=c['size'], budget_x=c['budget'], aoff=c['aoff'],
                    clean_score=round(vmean, 4), range_m=round(vrange, 1),
                    decoy_points=n_decoy, within_old=int(n_decoy <= INJ_OLD),
                    within_modern=int(n_decoy <= INJ_MODERN),
                    min_score_after=round(min_s, 4), erased=int(below > 0)))
            print(f'  {scene} {vcls:10s} clean {vmean:.2f} range {vrange:.0f} m done', flush=True)

    # dose-response per axis: erasure rate + decoy point count at each level
    def level_key(c):
        return {'K': c['K'], 'budget': c['budget'], 'size': c['size'], 'aoff': c['aoff']}

    curve = {}
    for axis in AXES:
        pts = [r for r in per_row if r['axis'] == axis]
        levels = {}
        for lv in sorted({r[{'K': 'K', 'budget': 'budget_x', 'size': 'size_x', 'aoff': 'aoff'}[axis]]
                          for r in pts}):
            col = {'K': 'K', 'budget': 'budget_x', 'size': 'size_x', 'aoff': 'aoff'}[axis]
            g = [r for r in pts if r[col] == lv]
            n = len(g)
            levels[str(lv)] = dict(
                n=n,
                erasure_rate=round(sum(r['erased'] for r in g) / n, 3) if n else None,
                median_decoy_points=int(np.median([r['decoy_points'] for r in g])) if n else None,
                frac_within_modern=round(sum(r['within_modern'] for r in g) / n, 3) if n else None,
                frac_within_old=round(sum(r['within_old'] for r in g) / n, 3) if n else None)
        curve[axis] = levels

    base_g = [r for r in per_row if r['K'] == 10 and r['size_x'] == 1.0
              and r['budget_x'] == 1.0 and r['aoff'] == 0]
    n_vic = len({(r['scene'], r['victim']) for r in per_row})
    stamp = timestamp()
    summary = dict(timestamp=stamp, source_run=RUN, n_victims=n_vic, n_rows=len(per_row),
                   after=AFTER, injection_ceilings=dict(old=INJ_OLD, modern=INJ_MODERN),
                   baseline=dict(n=len(base_g),
                                 erasure_rate=round(sum(r['erased'] for r in base_g) / len(base_g), 3),
                                 median_decoy_points=int(np.median([r['decoy_points'] for r in base_g]))),
                   dose_response=curve,
                   note='Erasure rate vs attacker effort along K (duration), injected-point budget, and '
                        'decoy size, with the fraction of configs inside the demonstrated 200-pt (old) and '
                        '6,500-pt (modern) injection ceilings. Read erasure gains only where frac_within_* '
                        'stays high: a gain that needs decoy_points above the ceiling is not realizable.')
    json.dump(summary, open(table_path(EXP, 'summary', stamp, 'json'), 'w'), indent=2)
    if per_row:
        with open(table_path(EXP, 'curve', stamp, 'csv'), 'w', newline='') as f:
            w = _csv.DictWriter(f, fieldnames=list(per_row[0]))
            w.writeheader(); w.writerows(per_row)
    print(json.dumps(summary, indent=2))
    print(f"wrote {table_path(EXP, 'summary', stamp, 'json').parent}/*_{stamp}")


if __name__ == '__main__':
    main()
