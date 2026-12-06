"""exp_34 -- Cue-strength dose-response: does a victim's physical sparsity predict erasure?

The authors motivate tracking-by-attention by its ability to detect objects with
"weak visual cues" (JDT3D talk, 0:21-0:25). That dependence is the attack surface: the
weaker an object's per-frame LiDAR evidence, the more it leans on the carried track
query -- the thing our spoof corrupts. This experiment turns that into an
attacker-effectiveness result using only quantities an attacker can observe WITHOUT
querying the model (range, and -- optionally -- points-on-object), so it reads as a
black-box target-selection capability rather than a model-internal confidence story.

No model passes. Pure join of two existing per-victim tables:
  - exp23_oracle_audit/victims_<run>.csv : scene,victim,vclass,clean_score,sel_erased,sel_frames,heldout_rate
  - exp06_jdt3d_optimized_attack/victims_<run>.csv : victim_range_m  (join on scene,victim)

Outputs (house conventions):
  results/tables/exp34_cue_dose_response/summary_<ts>.json
  results/tables/exp34_cue_dose_response/victims_joined_<ts>.csv
  results/figures/exp34_cue_dose_response/cue_dose_<ts>.{pdf,png}        (dose-response + logistic)
  results/figures/exp34_cue_dose_response/blackbox_select_<ts>.{pdf,png} (attacker picks by range alone)

Run:  python scripts/exp_34_cue_dose_response.py [--run 20261020_015306]
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import matplotlib.pyplot as plt  # noqa: E402
from reclat.figstyle import PALETTE, apply, grid, finish, save, tex  # noqa: E402
from reclat.paths import figure_path, table_path, timestamp  # noqa: E402

AUDIT = 'exp23_oracle_audit'          # audited deterministic selection (21/75 = 28% headline)
GEOM = 'exp06_jdt3d_optimized_attack'  # per-victim geometry (range)
EXP = 'exp34_cue_dose_response'
TAU_CTX = 0.4                          # reporting threshold (context only)


# ---------- small stats, no heavy deps ----------
def wilson(k, n, z=1.96):
    """Wilson 95% CI for a binomial proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    xm, ym = x - x.mean(), y - y.mean()
    denom = np.sqrt((xm * xm).sum() * (ym * ym).sum())
    return float((xm * ym).sum() / denom) if denom else float('nan')


def fit_logistic(X, y, l2=1e-4):
    """Logistic regression via BFGS. X includes an intercept column. Stable NLL."""
    X, y = np.asarray(X, float), np.asarray(y, float)

    def nll(b):
        z = X @ b
        ll = np.sum(np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z))))
        return ll + l2 * np.sum(b[1:] ** 2)

    res = minimize(nll, np.zeros(X.shape[1]), method='BFGS')
    return res.x


def auc(score, y):
    """ROC AUC via the Mann-Whitney U statistic (average ranks for ties)."""
    score, y = np.asarray(score, float), np.asarray(y, int)
    order = np.argsort(score, kind='mergesort')
    s_sorted = score[order]
    ranks = np.empty(len(score), float)
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float('nan')
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='20261020_015306')
    ap.add_argument('--geom-run', default=None, help='exp06 range run if different from --run')
    _a = ap.parse_args()
    run = _a.run
    geom_run = _a.geom_run or run
    ts = timestamp()

    # ---------- load + join ----------
    aud = {(r['scene'], r['victim']): r
           for r in csv.DictReader(open(table_path(AUDIT, 'victims', run, 'csv')))}
    geo = {(r['scene'], r['victim']): r
           for r in csv.DictReader(open(table_path(GEOM, 'victims', geom_run, 'csv')))}
    rows = []
    for k, a in aud.items():
        g = geo.get(k)
        if g is None:
            continue
        rows.append(dict(
            scene=k[0], victim=k[1], vclass=a['vclass'],
            clean_score=float(a['clean_score']),
            range_m=float(g['victim_range_m']),
            erased=int(a['sel_erased']),
            frames=int(a['sel_frames']),
            heldout=float(a['heldout_rate']),
        ))
    n = len(rows)
    rng = np.array([r['range_m'] for r in rows])
    sco = np.array([r['clean_score'] for r in rows])
    era = np.array([r['erased'] for r in rows])
    frm = np.array([r['frames'] for r in rows])
    print(f'joined victims: {n}   erased: {int(era.sum())} ({100*era.mean():.0f}%)')

    # ---------- binned dose-response ----------
    def binned(vals, edges):
        out = []
        los = [-np.inf] + edges
        his = edges + [np.inf]
        for lo, hi in zip(los, his):
            m = (vals > lo) & (vals <= hi)
            k, nn = int(era[m].sum()), int(m.sum())
            lo_ci, hi_ci = wilson(k, nn)
            out.append(dict(lo=lo, hi=hi, n=nn, erased=k,
                            rate=(k / nn if nn else 0.0), ci=[lo_ci, hi_ci],
                            mean_val=float(vals[m].mean()) if nn else None,
                            persist_median=(float(np.median(frm[m & (era == 1)]))
                                            if (m & (era == 1)).any() else None)))
        return out

    range_bins = binned(rng, [10.0, 20.0, 30.0])
    score_bins = binned(sco, [0.5, 0.7, 0.9])

    # ---------- logistic models ----------
    # univariate P(erase | range), raw range for an interpretable curve
    b_rng = fit_logistic(np.c_[np.ones(n), rng], era)
    # multivariate on standardized predictors (comparable coefficients)
    zr = (rng - rng.mean()) / rng.std()
    zs = (sco - sco.mean()) / sco.std()
    b_multi = fit_logistic(np.c_[np.ones(n), zr, zs], era)
    auc_rng = auc(rng, era)             # range alone, attacker-observable
    auc_sco = auc(-sco, era)            # low score -> erased, so negate
    models = dict(
        univ_range=dict(intercept=float(b_rng[0]), coef_range=float(b_rng[1]),
                        auc=auc_rng,
                        range_at_p50=float(-b_rng[0] / b_rng[1]) if b_rng[1] else None),
        multi_standardized=dict(intercept=float(b_multi[0]),
                                coef_range_z=float(b_multi[1]),
                                coef_score_z=float(b_multi[2])),
        auc_score_only=auc_sco,
    )

    corrs = dict(erased_range=pearson(rng, era),
                 erased_score=pearson(sco, era),
                 range_score=pearson(rng, sco))

    # ---------- attacker-observability: select by range alone (no model access) ----------
    # For each threshold r0, "attack every victim with range >= r0".
    select = []
    n_er = int(era.sum())
    for r0 in np.arange(0.0, float(rng.max()) + 5.0, 2.5):
        sel = rng >= r0
        ns = int(sel.sum())
        if ns == 0:
            continue
        hit = int(era[sel].sum())
        select.append(dict(r0=float(r0), n_selected=ns,
                           erasure_rate=hit / ns,           # precision of the picked set
                           recall=hit / n_er if n_er else 0.0,
                           captured=hit))
    # a readable operating point: the smallest threshold whose selected set is >=50% erased
    op = next((s for s in select if s['erasure_rate'] >= 0.50), None)

    # ---------- write tables ----------
    summary = dict(timestamp=ts, source_run=run, n_victims=n,
                   overall_erasure=dict(erased=int(era.sum()), n=n, rate=float(era.mean())),
                   tau_context=TAU_CTX,
                   range_bins=range_bins, score_bins=score_bins,
                   correlations=corrs, models=models,
                   blackbox_selection=dict(curve=select, op_point_50pct=op),
                   note=('Cue-strength dose-response. range_m is ego-relative and attacker-observable '
                         '(no model query needed). range/score are collinear (see correlations.range_score); '
                         'treat as one weak-cue construct, not independent predictors. n small -> CIs are Wilson 95%. '
                         'Erasure/persistence from the audited deterministic selection (exp23), matching the 28% headline.'))
    with open(table_path(EXP, 'summary', ts, 'json'), 'w') as f:
        json.dump(summary, f, indent=2)
    with open(table_path(EXP, 'victims_joined', ts, 'csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ============ FIGURE 1: dose-response + logistic ============
    apply()
    fig, ax = plt.subplots()
    # empirical binned points with Wilson CI, at each bin's mean range
    xs = [b['mean_val'] for b in range_bins if b['n'] > 0]
    ys = [100 * b['rate'] for b in range_bins if b['n'] > 0]
    lo = [100 * (b['rate'] - b['ci'][0]) for b in range_bins if b['n'] > 0]
    hi = [100 * (b['ci'][1] - b['rate']) for b in range_bins if b['n'] > 0]
    ns = [b['n'] for b in range_bins if b['n'] > 0]
    # fitted logistic curve
    gx = np.linspace(0, rng.max() + 2, 200)
    gy = 100 / (1 + np.exp(-(b_rng[0] + b_rng[1] * gx)))
    ax.plot(gx, gy, color=PALETTE['grey'], linewidth=1.8, zorder=2,
            label=tex('logistic fit'))
    ax.errorbar(xs, ys, yerr=[lo, hi], fmt='o', color=PALETTE['red'],
                markeredgecolor='black', markeredgewidth=0.8, markersize=6,
                ecolor=PALETTE['red'], elinewidth=1.2, capsize=3, zorder=3,
                label=tex('erasure rate (95% CI)'))
    for x, y, nn in zip(xs, ys, ns):
        ax.annotate(tex(f'n={nn}'), (x, y), textcoords='offset points',
                    xytext=(6, 6), fontsize=7, color=PALETTE['grey'])
    ax.set_xlabel(tex('victim range (m)  --  sparser cue'))
    ax.set_ylabel(tex('erased (%)'))
    ax.set_ylim(-5, 105)
    ax.set_xlim(0, rng.max() + 2)
    grid(ax)
    finish(ax, legend_loc='upper left')
    save(fig, figure_path(EXP, 'cue_dose', ts, 'pdf'))

    # ============ FIGURE 2: black-box target selection ============
    fig2, ax2 = plt.subplots()
    r0s = [s['r0'] for s in select]
    prec = [100 * s['erasure_rate'] for s in select]
    rec = [100 * s['recall'] for s in select]
    ax2.plot(r0s, prec, color=PALETTE['red'], linewidth=1.8, marker='o', markersize=3,
             markeredgecolor='black', markeredgewidth=0.5, zorder=3,
             label=tex('erasure rate of picked set'))
    ax2.plot(r0s, rec, color=PALETTE['blue'], linewidth=1.8, marker='s', markersize=3,
             markeredgecolor='black', markeredgewidth=0.5, zorder=3,
             label=tex('erased victims captured'))
    if op is not None:
        ax2.axvline(op['r0'], color=PALETTE['grey'], linewidth=1, linestyle='--', zorder=1)
        ax2.annotate(tex(f"pick ≥ {op['r0']:.0f} m: {100*op['erasure_rate']:.0f}% erased"),
                     (op['r0'], 97), textcoords='offset points', xytext=(-4, 0),
                     ha='right', va='top', fontsize=7, color=PALETTE['grey'])
    ax2.set_xlabel(tex('select victims with range ≥ r0  (m)'))
    ax2.set_ylabel(tex('percent'))
    ax2.set_ylim(-5, 105)
    grid(ax2)
    finish(ax2, legend_loc='lower left')
    save(fig2, figure_path(EXP, 'blackbox_select', ts, 'pdf'))

    # ---------- console report ----------
    print('\nERASURE by RANGE bin:')
    for b in range_bins:
        lab = f"<= {b['hi']:.0f}" if b['lo'] == -np.inf else (f"> {b['lo']:.0f}" if b['hi'] == np.inf else f"{b['lo']:.0f}-{b['hi']:.0f}")
        print(f"  {lab:>9} m : n={b['n']:2d}  erased={100*b['rate']:4.0f}%  "
              f"CI[{100*b['ci'][0]:.0f},{100*b['ci'][1]:.0f}]")
    print(f"\ncorr(erased,range)={corrs['erased_range']:+.3f}  "
          f"corr(erased,score)={corrs['erased_score']:+.3f}  "
          f"corr(range,score)={corrs['range_score']:+.3f}")
    print(f"AUC range-only={auc_rng:.3f}   AUC score-only={auc_sco:.3f}   "
          f"P(erase)=50% at range={models['univ_range']['range_at_p50']:.1f} m")
    if op:
        print(f"black-box: pick range>={op['r0']:.0f} m -> {op['n_selected']} victims, "
              f"{100*op['erasure_rate']:.0f}% erased, captures {100*op['recall']:.0f}% of all erased")
    print(f"\nwrote tables -> {table_path(EXP, 'summary', ts, 'json')}")
    print(f"wrote figures -> {figure_path(EXP, 'cue_dose', ts, 'pdf')}")
    print(f"                {figure_path(EXP, 'blackbox_select', ts, 'pdf')}")


if __name__ == '__main__':
    main()
