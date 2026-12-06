"""Seed audit: regenerate the headline + perturbation ablation with a deterministic,
process-stable seeding protocol and reported variability (reproducibility reviewer, Track A1).

The 27% / 24% / 21.3% spread across exp_06 / exp_19 / exp_20 came from two things: the decoy's
points are randomly subsampled (stochastic), and the replay scripts seeded per victim with Python
`hash((scene,vid))`, which is salted per process (PYTHONHASHSEED) so the "fixed" seed was not fixed
across runs. A few borderline victims near tau=0.4 flip. State resets are NOT the cause
(get/set/reset are correct).

This script fixes the protocol: for each victim at its recorded best placement, it restores the
explicit pre-attack state, replays the identical input, and seeds the decoy RNG deterministically
via hashlib (stable across processes). The deterministic modes (none, removal-only) run once; the
stochastic modes (injection-only, full decoy) run over N_SEEDS seeds, so the headline is reported
as a mean with its spread over seeds.

GPU. Reuses exp_06 (ACTIVE/CAR/find) and exp_20 (perturb).

Run:  conda activate reclat && python scripts/exp_22_seed_audit.py \
          --version v1.0-trainval --dataroot ~/data/nuscenes_trainval --seeds 8
Output: results/tables/exp22_seed_audit/{cases,summary}_<ts>.{csv,json}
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
from exp_06_jdt3d_optimized_attack import ACTIVE, find  # noqa: E402
from exp_20_attack_baselines import perturb  # noqa: E402
from reclat.data import SceneStream, assemble  # noqa: E402
from reclat.jdt3d import JDT3DTracker  # noqa: E402
from reclat.paths import table_path, timestamp  # noqa: E402

EXP = 'exp22_seed_audit'
EXP6, RUN = 'exp06_jdt3d_optimized_attack', '20261016_173651'
K, AFTER = 10, 6
DET_MODES = ['none', 'removal']            # deterministic: one run each
STOCH_MODES = ['injection', 'full']        # stochastic decoy sampling: loop over seeds
BANDS = [('<=0.5', 0, 0.5), ('0.5-0.7', 0.5, 0.7), ('0.7-0.9', 0.7, 0.9), ('>0.9', 0.9, 1.01)]


def stable_seed(*parts):
    """Process-independent 64-bit seed from the arguments (unlike Python's salted hash())."""
    h = hashlib.sha256('|'.join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:16], 16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--version', default='v1.0-trainval')
    ap.add_argument('--dataroot', default='/home/abdallah/data/nuscenes_trainval')
    ap.add_argument('--seeds', type=int, default=8)
    args = ap.parse_args()
    rows = list(_csv.DictReader(open(table_path(EXP6, 'victims', RUN, 'csv'))))
    print(f'{len(rows)} victims; {len(DET_MODES)} deterministic + {len(STOCH_MODES)}x{args.seeds} '
          f'stochastic replays each', flush=True)

    from nuscenes.nuscenes import NuScenes
    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    names = [s['name'] for s in nusc.scene]
    trk = JDT3DTracker()

    by_scene = {}
    for r in rows:
        by_scene.setdefault(r['scene'], []).append(r)

    cases = []   # one row per (victim, mode, seed)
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
            a = int(r['attack_key'])
            if a >= len(keys):
                continue
            k0 = keys[a]
            attacked = range(k0 - K, k0)
            dirty = [i for i in keys if any(j in attacked for j in range(i - trk.n_sweeps, i + 1))]
            follow = [i for i in keys if i > dirty[-1]][:AFTER]
            vid = r['victim']
            if not follow or vid not in clean[k0].ids or any(vid not in clean[i].ids for i in follow):
                continue
            vlabel = int(clean[k0].labels[clean[k0].ids.index(vid)])
            vbox = {i: clean[i].boxes[clean[i].ids.index(vid)] for i in [k0] + follow}
            vscore = {i: float(clean[i].scores[clean[i].ids.index(vid)]) for i in follow}
            vcenter = vbox[k0][:3].astype(np.float32)
            bd = float(r['best_distance_m']); ba = np.radians(float(r['best_angle_deg']))
            yaw = np.radians(float(r['best_yaw_deg']))
            decoy = (vbox[k0][:3] + np.array([bd * np.cos(ba), bd * np.sin(ba), 0.0])).astype(np.float32)
            cscore = round(float(r['victim_clean_mean_score']), 3)

            def run_once(mode, seed):
                rng = np.random.default_rng(stable_seed(seed, scene, vid))
                cl = perturb(stream, clouds, mode, decoy, yaw, vcenter, k0, attacked, rng)
                trk.set_state(before[dirty[0]])           # explicit pre-attack state restore
                for i in dirty:
                    step(cl, i, False)
                below = 0
                for i in follow:
                    out = step(clouds, i, True)
                    j = find(out, vbox[i], vlabel)
                    s = float(out.scores[j]) if j >= 0 else 0.0
                    below += int(s < ACTIVE <= vscore[i])
                return int(below > 0), below

            for mode in DET_MODES:
                er, fr = run_once(mode, 0)
                cases.append(dict(scene=scene, victim=vid, vclass=r['victim_class'], clean_score=cscore,
                                  mode=mode, seed=-1, erased=er, frames=fr))
            for mode in STOCH_MODES:
                for seed in range(args.seeds):
                    er, fr = run_once(mode, seed)
                    cases.append(dict(scene=scene, victim=vid, vclass=r['victim_class'], clean_score=cscore,
                                      mode=mode, seed=seed, erased=er, frames=fr))
            print(f"  {scene} {r['victim_class']:10s} clean {cscore:.2f} done", flush=True)

    # ---- aggregate ----
    def rate(subset):
        return round(sum(c['erased'] for c in subset) / len(subset), 4) if subset else None

    victims = sorted({(c['scene'], c['victim']) for c in cases})
    n_vic = len(victims)
    summary = dict(timestamp=timestamp(), source_run=RUN, n_victims=n_vic, n_seeds=args.seeds,
                   seeding='sha256(seed|scene|victim) -> process-stable', modes={})
    for mode in DET_MODES:
        sub = [c for c in cases if c['mode'] == mode]
        summary['modes'][mode] = dict(deterministic=True, erasure_rate=rate(sub),
                                      mean_frames=round(float(np.mean([c['frames'] for c in sub])), 3))
    for mode in STOCH_MODES:
        per_seed = []
        for seed in range(args.seeds):
            sub = [c for c in cases if c['mode'] == mode and c['seed'] == seed]
            per_seed.append(rate(sub))
        per_seed = [x for x in per_seed if x is not None]
        summary['modes'][mode] = dict(
            deterministic=False, n_seeds=len(per_seed),
            erasure_rate_mean=round(float(np.mean(per_seed)), 4),
            erasure_rate_std=round(float(np.std(per_seed)), 4),
            erasure_rate_min=round(float(np.min(per_seed)), 4),
            erasure_rate_max=round(float(np.max(per_seed)), 4),
            per_seed=[round(x, 4) for x in per_seed])
    # headline band breakdown for the full decoy (mean rate per band over seeds)
    band_full = {}
    for nm, lo, hi in BANDS:
        per_seed = []
        for seed in range(args.seeds):
            sub = [c for c in cases if c['mode'] == 'full' and c['seed'] == seed and lo <= c['clean_score'] < hi]
            if sub:
                per_seed.append(rate(sub))
        if per_seed:
            band_full[nm] = dict(n=len([c for c in cases if c['mode'] == 'full' and c['seed'] == 0
                                        and lo <= c['clean_score'] < hi]),
                                 rate_mean=round(float(np.mean(per_seed)), 4),
                                 rate_std=round(float(np.std(per_seed)), 4))
    summary['full_decoy_by_band'] = band_full
    summary['note'] = ('Deterministic process-stable seeding. none/removal are deterministic (1 run); '
                       'injection/full report mean+/-std over seeds. This replaces the "up to call-order" '
                       'caveat with a measured spread; the headline full-decoy rate is '
                       f"{summary['modes']['full']['erasure_rate_mean']:.3f} "
                       f"+/- {summary['modes']['full']['erasure_rate_std']:.3f} over {args.seeds} seeds.")

    stamp = summary['timestamp']
    with open(table_path(EXP, 'cases', stamp, 'csv'), 'w', newline='') as f:
        w = _csv.DictWriter(f, fieldnames=list(cases[0])); w.writeheader(); w.writerows(cases)
    json.dump(summary, open(table_path(EXP, 'summary', stamp, 'json'), 'w'), indent=2)
    print(json.dumps(summary, indent=2))
    print(f"wrote {table_path(EXP, 'summary', stamp, 'json').parent}/*_{stamp}")


if __name__ == '__main__':
    main()
