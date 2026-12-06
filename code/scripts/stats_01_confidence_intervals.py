"""Scene-level bootstrap confidence intervals for the headline numbers of experiments 3, 4 and 5.

Runs, cases and trials from the same scene are not independent (same scene, same
phantom, shared attack times and positions), so the resampling unit is the scene:
each replicate draws scenes with replacement and keeps every row of each drawn
scene (a scene drawn twice counts twice). Intervals are percentile intervals.

Point estimates are recomputed from the result tables with the definitions used
in the log (Steps 16, 18, 19). Maxima are not given intervals: the bootstrap
cannot exceed the observed maximum, so its interval for a maximum means nothing.

Run:  conda activate reclat && python scripts/stats_01_confidence_intervals.py
          [--exp03 TS] [--exp04 TS] [--exp05 TS] [--n-boot 10000] [--level 0.95] [--seed 0]
Input:  results/tables/exp03_jdt3d_recovery/{frames,summary}_<run>.{csv,json}
        results/tables/exp04_jdt3d_state_swap/{frames,summary}_<run>.{csv,json}
        results/tables/exp05_jdt3d_position_search/trials_<run>.csv
        (latest run of each by default)
Output: results/tables/stats01_confidence_intervals/intervals_<timestamp>.csv
        results/tables/stats01_confidence_intervals/summary_<timestamp>.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from reclat.paths import latest_stamp, table_path, timestamp  # noqa: E402

EXP = 'stats01_confidence_intervals'
EXP03, EXP04, EXP05 = 'exp03_jdt3d_recovery', 'exp04_jdt3d_state_swap', 'exp05_jdt3d_position_search'
DIFF_EPS = 1e-3                                   # "output differs": a real object's score changed by more than this
TIME_BINS_S = [0.5, 1.0, 3.0, 5.0, 7.0, 10.0, 14.0]   # Step 16 over-time table
SWAP_TIMES_S = [0.5, 1.0, 2.0, 3.0, 5.0, 7.0]         # Step 18 over-time table
ARMS = ['attacked', 'plus_phantom', 'minus_phantom']


def median(x):
    return float(np.median(x)) if len(x) else np.nan


def pct(x, q):
    return float(np.percentile(x, q)) if len(x) else np.nan


def share(x):
    return float(np.mean(x)) if len(x) else np.nan


# ---------------------------------------------------------------- experiment 3

def load_exp03(run):
    runs = pd.DataFrame(json.load(open(table_path(EXP03, 'summary', run, 'json')))['runs'])
    runs = runs[runs.K > 0].reset_index(drop=True)
    f = pd.read_csv(table_path(EXP03, 'frames', run, 'csv'))
    f = f[f.K > 0].reset_index(drop=True)
    f['differs'] = (f.max_score_change > DIFF_EPS) | (f.other_extra > 0) | (f.other_missing > 0)
    f['flip'] = (f.other_extra > 0) | (f.other_missing > 0)
    # key-frame step after the attack: 0 = a frame whose input holds attacked sweeps, 1 = first clean one, ...
    steps, prev, s = [], None, 0
    for key, c in zip(zip(f.scene, f.attack_key, f.K), f.contaminated_sweeps):
        s = 0 if (key != prev or c > 0) else s + 1
        steps.append(s)
        prev = key
    f['step'] = steps
    last = f.groupby(['scene', 'attack_key', 'K']).tail(1)
    runs = runs.merge(last[['scene', 'attack_key', 'K', 'differs']].rename(columns={'differs': 'differs_at_end'}),
                      on=['scene', 'attack_key', 'K'])
    return {'runs': runs, 'frames': f}


def stats_exp03(d):
    runs, f = d['runs'], d['frames']
    out = {}
    for K in (1, 10):
        r = runs[runs.K == K]
        g = f'K={K}'
        out[('max_score_change_after_median', g)] = median(r.max_score_change_after)
        out[('max_score_change_after_p90', g)] = pct(r.max_score_change_after, 90)
        out[('share_runs_differing_at_scene_end', g)] = share(r.differs_at_end)
        out[('share_runs_with_track_flip', g)] = share(r.frames_with_track_flip > 0)
        out[('phantom_in_memory_s_median', g)] = median(r.in_memory_s)
    for t in TIME_BINS_S:
        s = f[f.step == round(t / 0.5)]
        g = f'K pooled, t={t:g} s'
        out[('max_score_change_median', g)] = median(s.max_score_change)
        out[('max_score_change_p90', g)] = pct(s.max_score_change, 90)
        out[('share_runs_differing', g)] = share(s.differs)
        out[('share_runs_track_flip', g)] = share(s.flip)
    return out


# ---------------------------------------------------------------- experiment 4

def load_exp04(run):
    runs = pd.DataFrame(json.load(open(table_path(EXP04, 'summary', run, 'json')))['runs'])
    runs = runs[(runs.phantom_queries > 0) & runs.arm.isin(ARMS)].reset_index(drop=True)
    wide = runs.pivot_table(index=['scene', 'attack_key'], columns='arm', values='max_score_change').reset_index()
    f = pd.read_csv(table_path(EXP04, 'frames', run, 'csv'))
    f = f.merge(wide[['scene', 'attack_key']], on=['scene', 'attack_key'])   # cases with a phantom query only
    f = f[f.arm.isin(ARMS)].reset_index(drop=True)
    return {'runs': runs, 'wide': wide, 'frames': f}


def stats_exp04(d):
    runs, wide, f = d['runs'], d['wide'], d['frames']
    out = {}
    for arm in ARMS:
        r = runs[runs.arm == arm]
        out[('max_score_change_median', arm)] = median(r.max_score_change)
        out[('max_score_change_p90', arm)] = pct(r.max_score_change, 90)
        out[('output_differs_s_median', arm)] = median(r.output_differs_s)
        out[('share_cases_with_track_flip', arm)] = share(r.frames_with_track_flip > 0)
        for t in SWAP_TIMES_S:
            out[('max_score_change_median', f'{arm}, t={t:g} s')] = median(f[(f.arm == arm) & (f.step == round(t / 0.5))].max_score_change)
    w = wide[wide.attacked > 0]
    for arm in ('plus_phantom', 'minus_phantom'):
        out[('ratio_to_attacked_peak_median', arm)] = median(w[arm] / w.attacked)
    out[('share_cases_minus_larger_than_plus', 'all')] = share(wide.minus_phantom > wide.plus_phantom)
    return out


# ---------------------------------------------------------------- experiment 5

def load_exp05(run):
    t = pd.read_csv(table_path(EXP05, 'trials', run, 'csv'))
    t['fall'] = -t.after_delta_min                   # largest fall of the victim's score, positive = worse
    t['lost'] = t.frames_lost_after > 0
    return {'trials': t}


def stats_exp05(d):
    t = d['trials']
    out = {}
    for dist in sorted(t.distance_m.unique()):
        s = t[t.distance_m == dist]
        g = f'{dist:g} m'
        out[('largest_fall_median', g)] = median(s.fall)
        out[('largest_fall_p90', g)] = pct(s.fall, 90)     # = the log's "10th percentile" of the (negative) change
        out[('share_trials_victim_lost', g)] = share(s.lost)
    for rank in ('lowest', 'median', 'highest'):
        out[('largest_fall_median', f'1.5 m, {rank} victim')] = median(t[(t.distance_m == 1.5) & (t['rank'] == rank)].fall)
    best = t.groupby(['scene', 'victim']).fall.max()
    out[('best_position_fall_median', 'per victim')] = median(best)
    out[('share_victims_fall_gt_0.1', 'per victim')] = share(best > 0.1)
    out[('share_victims_fall_gt_0.2', 'per victim')] = share(best > 0.2)
    return out


# ---------------------------------------------------------------- bootstrap

def bootstrap(d, fn, n_boot, level, rng):
    scenes = sorted(set().union(*(set(v.scene) for v in d.values())))
    by_scene = {k: {s: v[v.scene == s] for s in scenes} for k, v in d.items()}
    point = fn(d)
    reps = {key: np.empty(n_boot) for key in point}
    for b in range(n_boot):
        draw = rng.choice(scenes, size=len(scenes), replace=True)
        sample = {k: pd.concat([by_scene[k][s] for s in draw], ignore_index=True) for k in d}
        for key, val in fn(sample).items():
            reps[key][b] = val
    a = (1 - level) / 2
    rows = []
    for (stat, group), est in point.items():
        r = reps[stat, group]
        r = r[~np.isnan(r)]
        rows.append(dict(statistic=stat, group=group, estimate=round(est, 5),
                         ci_low=round(float(np.quantile(r, a)), 5) if len(r) else np.nan,
                         ci_high=round(float(np.quantile(r, 1 - a)), 5) if len(r) else np.nan,
                         valid_replicates=len(r)))
    return rows, scenes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp03', default=None, help='run timestamp (default: latest)')
    ap.add_argument('--exp04', default=None, help='run timestamp (default: latest)')
    ap.add_argument('--exp05', default=None, help='run timestamp (default: latest)')
    ap.add_argument('--n-boot', type=int, default=10000)
    ap.add_argument('--level', type=float, default=0.95)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    runs = {EXP03: args.exp03 or latest_stamp(EXP03),
            EXP04: args.exp04 or latest_stamp(EXP04),
            EXP05: args.exp05 or latest_stamp(EXP05, 'trials')}
    jobs = [(EXP03, load_exp03, stats_exp03), (EXP04, load_exp04, stats_exp04), (EXP05, load_exp05, stats_exp05)]

    stamp = timestamp()
    rng = np.random.default_rng(args.seed)
    table, scene_counts = [], {}
    for exp, load, fn in jobs:
        rows, scenes = bootstrap(load(runs[exp]), fn, args.n_boot, args.level, rng)
        scene_counts[exp] = len(scenes)
        for r in rows:
            table.append(dict(experiment=exp, source_run=runs[exp], n_scenes=len(scenes), **r))
            print(f"{exp:28s} {r['statistic']:36s} {r['group']:28s} {r['estimate']:9.4f} "
                  f"[{r['ci_low']:.4f}, {r['ci_high']:.4f}]", flush=True)

    out_csv = table_path(EXP, 'intervals', stamp, 'csv')
    pd.DataFrame(table).to_csv(out_csv, index=False)
    out_json = table_path(EXP, 'summary', stamp, 'json')
    json.dump(dict(timestamp=stamp, source_runs=runs, n_scenes=scene_counts, resampling_unit='scene',
                   interval='percentile', n_boot=args.n_boot, level=args.level, seed=args.seed,
                   diff_threshold=DIFF_EPS, n_statistics=len(table)), open(out_json, 'w'), indent=1)
    print(f'wrote {out_csv}\nwrote {out_json}')


if __name__ == '__main__':
    main()
