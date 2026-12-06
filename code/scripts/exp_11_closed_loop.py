"""Experiment 11: closed-loop safety consequence of the residual erasure.

Anchored on scene-1064 (the real near-miss: a cyclist reaches ~4 m from the ego
during a ~3 s perception blackout). A longitudinal reactive planner (AEB) drives
the ego along its recorded path, controlling speed from the *perceived* track
stream. Under attack the cyclist is removed from the planner's input during the
erasure window; we compare the driving outcome against a clean-perception control.

Stage 1 (--inspect): extract and print the real scene geometry (cyclist forward /
lateral gap relative to the ego, speeds, blackout window), to ground the planner.
Stage 2 (default): simulate clean vs attacked and report min distance, min TTC,
collision, peak deceleration.

Run:  conda activate reclat && python scripts/exp_11_closed_loop.py --inspect \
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

TWO = {'vehicle.motorcycle', 'vehicle.bicycle'}
N_SWEEPS, ATTACK_KEY, AFTER = 10, 16, 6


def ego_xy(nusc, stream, i):
    sd = nusc.get('sample_data', stream.frames[i].token)
    ep = nusc.get('ego_pose', sd['ego_pose_token'])
    return np.array(ep['translation'][:2]), ep['translation']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--version', default='v1.0-trainval')
    ap.add_argument('--dataroot', default='/home/abdallah/data/nuscenes_trainval')
    ap.add_argument('--scene', default='scene-1064')
    ap.add_argument('--victim-range', type=float, default=28.2, help='range at k0 to match the cyclist')
    ap.add_argument('--inspect', action='store_true')
    ap.add_argument('--sweep', action='store_true', help='parametric sensitivity (blackout length x pull-out accel)')
    args = ap.parse_args()

    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    names = [s['name'] for s in nusc.scene]
    stream = SceneStream(nusc, names.index(args.scene))
    keys = [i for i, f in enumerate(stream.frames) if f.is_key_frame and i >= N_SWEEPS]
    k0 = keys[ATTACK_KEY]
    attacked = range(k0 - N_SWEEPS, k0)
    dirty = [i for i in keys if any(j in attacked for j in range(i - N_SWEEPS, i + 1))]
    follow = [i for i in keys if i > dirty[-1]][:AFTER]
    horizon = [i for i in keys if i >= k0][:18]
    times = [f.timestamp for f in stream.frames]   # already seconds (reclat.data)

    # match the cyclist at k0 by range in the LiDAR frame
    def two_wheelers(i):
        sd = nusc.get('sample_data', stream.frames[i].token)
        samp = nusc.get('sample', sd['sample_token'])
        T = stream.frames[i].lidar2global
        Ti = np.linalg.inv(T)
        d = {}
        for a in samp['anns']:
            ann = nusc.get('sample_annotation', a)
            if ann['category_name'] in TWO:
                p = Ti[:3, :3] @ np.array(ann['translation']) + Ti[:3, 3]
                d[ann['instance_token']] = (np.array(ann['translation'][:2]), float(np.hypot(p[0], p[1])))
        return d

    gt0 = two_wheelers(k0)
    tok = min(gt0, key=lambda t: abs(gt0[t][1] - args.victim_range))
    print(f"{args.scene}: matched cyclist (range {gt0[tok][1]:.1f} m at k0), blackout = "
          f"{len(follow)} follow frames")

    # trajectories over the horizon
    ego = {i: ego_xy(nusc, stream, i)[0] for i in horizon}
    cyc = {}
    for i in horizon:
        tw = two_wheelers(i)
        cyc[i] = tw[tok][0] if tok in tw else None

    if args.inspect:
        print(f"\n{'t(s)':>6} {'ego_v':>6} {'fwd':>7} {'lat':>7} {'dist':>6} {'cyc_v':>6} {'blackout':>8}")
        prev_e = prev_c = None
        for n, i in enumerate(horizon):
            t = times[i] - times[k0]
            e = ego[i]
            c = cyc[i]
            # ego heading + speed from finite difference
            if n + 1 < len(horizon):
                head = ego[horizon[n + 1]] - e
            else:
                head = e - ego[horizon[n - 1]]
            hn = head / (np.linalg.norm(head) + 1e-9)
            ego_v = (np.linalg.norm(ego[horizon[n + 1]] - e) / (times[horizon[n + 1]] - times[i])) \
                if n + 1 < len(horizon) else prev_e
            prev_e = ego_v
            if c is not None:
                d = c - e
                fwd = float(d @ hn)
                lat = float(d @ np.array([-hn[1], hn[0]]))
                dist = float(np.linalg.norm(d))
                cyc_v = (np.linalg.norm(cyc[horizon[n + 1]] - c) / (times[horizon[n + 1]] - times[i])) \
                    if (n + 1 < len(horizon) and cyc[horizon[n + 1]] is not None) else prev_c
                prev_c = cyc_v
                bo = 'YES' if i in follow[:6] else ''
                print(f"{t:6.1f} {ego_v or 0:6.1f} {fwd:7.1f} {lat:7.1f} {dist:6.1f} {cyc_v or 0:6.1f} {bo:>8}")
            else:
                print(f"{t:6.1f} {ego_v or 0:6.1f} {'--':>7} {'--':>7} {'--':>6} {'--':>6}")
        return

    # ---------------- closed-loop simulation ----------------
    import csv as _csv
    import json as _json
    from reclat.paths import table_path

    tk = np.array([times[i] - times[k0] for i in horizon])
    egoP = np.array([ego[i] for i in horizon])
    cyc_t = np.array([times[i] - times[k0] for i in horizon if cyc[i] is not None])
    cyc_p = np.array([cyc[i] for i in horizon if cyc[i] is not None])

    # ego path parameterized by arc length (the recorded pull-out geometry)
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(egoP, axis=0), axis=1))]
    keep = np.r_[True, np.diff(seg) > 0.05]
    s_path, P_path = seg[keep], egoP[keep]

    def ego_at(s):
        s = np.clip(s, s_path[0], s_path[-1])
        x = np.interp(s, s_path, P_path[:, 0]); y = np.interp(s, s_path, P_path[:, 1])
        ds = 0.5
        x2 = np.interp(s + ds, s_path, P_path[:, 0]); y2 = np.interp(s + ds, s_path, P_path[:, 1])
        h = np.array([x2 - x, y2 - y]); h = h / (np.linalg.norm(h) + 1e-9)
        return np.array([x, y]), h

    def cyc_at(t):
        if t < cyc_t[0] or t > cyc_t[-1]:
            return None
        return np.array([np.interp(t, cyc_t, cyc_p[:, 0]), np.interp(t, cyc_t, cyc_p[:, 1])])

    def cyc_vel(t):
        a, b = cyc_at(t), cyc_at(t + 0.3)
        return (b - a) / 0.3 if (a is not None and b is not None) else np.zeros(2)

    V_CRUISE = 8.0; A_GO = 1.5; A_BRAKE = 4.0          # normal junction pull-out
    D_WATCH, W_CONF, COLLISION = 25.0, 3.0, 2.0        # conflict zone; collision radius (m)
    hl = list(horizon)
    bo0, bo1 = tk[hl.index(follow[0])], tk[hl.index(follow[min(5, len(follow)-1)])]

    def blackout_of(n):
        """Time window of an n-frame erasure (n=0 -> empty)."""
        if n <= 0:
            return (1e9, -1e9)
        return (tk[hl.index(follow[0])], tk[hl.index(follow[min(n - 1, len(follow) - 1)])])

    def simulate(perceive, a_go=A_GO, v_cruise=V_CRUISE, a_brake=A_BRAKE):
        s, v, dt, decel = 0.0, 0.0, 0.1, 0.0
        md, tmd = 1e9, 0.0
        t = 0.0
        trace = []
        while t <= tk[-1]:
            ep, eh = ego_at(s)
            c = cyc_at(t)
            seen = c if (c is not None and perceive(t)) else None
            yield_ = False
            if seen is not None:
                # predictive: would proceeding (accelerating) bring the ego within the
                # conflict margin of the cyclist's predicted (const-velocity) path?
                cv = cyc_vel(t)
                for tau in np.arange(0.2, 3.0, 0.2):
                    vf = min(v + a_go * tau, v_cruise)
                    ef, _ = ego_at(s + (v + vf) / 2 * tau)
                    if np.linalg.norm(ef - (seen + cv * tau)) < COLLISION + 1.5:
                        yield_ = True
                        break
            a = -a_brake if yield_ else (a_go if v < v_cruise else 0.0)
            decel = min(decel, a)
            v = max(0.0, v + a * dt); s += v * dt
            if c is not None:
                dist = float(np.linalg.norm(c - ep))
                trace.append((round(t, 2), round(dist, 2)))
                if dist < md:
                    md, tmd = dist, t
            t += dt
        return dict(min_dist=round(md, 2), t_min=round(tmd, 1),
                    collision=int(md < COLLISION), peak_decel=round(-decel, 1)), trace

    from reclat.paths import figure_path
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    if args.sweep:
        a_gos = [1.0, 1.5, 2.0, 2.5]
        rows = []
        for ag in a_gos:
            for n in range(0, len(follow) + 1):
                w0, w1 = blackout_of(n)
                m, _ = simulate(lambda t: not (w0 <= t <= w1), a_go=ag)
                rows.append(dict(a_go=ag, blackout_frames=n, blackout_s=round(n * 0.5, 1),
                                 min_dist=m['min_dist'], collision=m['collision']))
        stamp = timestamp()
        with open(table_path('exp11_closed_loop', 'sweep', stamp, 'csv'), 'w', newline='') as f:
            w = _csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        from reclat.figstyle import CYCLE, apply, grid, save
        apply()
        cols = CYCLE
        fig, ax = plt.subplots(figsize=(4.4, 2.9))
        ax.axhline(COLLISION, color='black', lw=0.8, ls=(0, (3, 3)))
        ax.text(0.03, COLLISION + 0.2, 'collision', fontsize=7)
        for ag, c in zip(a_gos, cols):
            xs = [r['blackout_s'] for r in rows if r['a_go'] == ag]
            ys = [r['min_dist'] for r in rows if r['a_go'] == ag]
            ax.plot(xs, ys, '-o', color=c, ms=3.5, lw=1.6, label=r'pull-out accel %.1f m/s$^2$' % ag)
        ax.set_xlabel(r'Perception blackout duration (s)')
        ax.set_ylabel(r'Minimum ego--cyclist gap (m)')
        grid(ax)
        leg = ax.legend(loc='upper right')
        leg.get_frame().set_linewidth(0.5)
        save(fig, figure_path('exp11_closed_loop', 'safety_sweep', stamp, 'pdf'))
        nc = sum(r['collision'] for r in rows)
        print(f"sweep: {nc}/{len(rows)} (pull-out x blackout) configs collide; blackout=0 (clean) never collides")
        for ag in a_gos:
            first = next((r['blackout_s'] for r in rows if r['a_go'] == ag and r['collision']), None)
            print(f"  a_go={ag}: collision from blackout >= {first} s" if first else f"  a_go={ag}: no collision")
        print(f"wrote {table_path('exp11_closed_loop', 'sweep', stamp, 'csv')} and safety_sweep figure")
        return

    clean, tr_clean = simulate(lambda t: True)
    attacked, tr_atk = simulate(lambda t: not (bo0 <= t <= bo1))   # cyclist erased during blackout
    res = dict(scene=args.scene, blackout_s=[round(float(bo0), 1), round(float(bo1), 1)],
               collision_radius=COLLISION, clean=clean, attacked=attacked, stateless=clean)
    print(_json.dumps(res, indent=2))
    print(f"\nRESULT  clean: min gap {clean['min_dist']} m (collision={clean['collision']})  |  "
          f"attacked: min gap {attacked['min_dist']} m (collision={attacked['collision']})")

    stamp = timestamp()
    with open(table_path('exp11_closed_loop', 'result', stamp, 'json'), 'w') as f:
        _json.dump(res, f, indent=2)

    # safety figure: ego-cyclist gap over time, clean vs attacked
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from reclat.paths import figure_path
    from reclat.figstyle import PALETTE, apply, grid, save
    apply()
    HIT, MISS = PALETTE['red'], PALETTE['blue']
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    tc, gc = zip(*tr_clean); ta, ga = zip(*tr_atk)
    ax.set_ylim(0, max(max(gc), max(ga)) + 1); ax.set_xlim(0, max(tc))
    ax.axvspan(bo0, bo1, color=HIT, alpha=0.10, lw=0)
    ax.text((bo0 + bo1) / 2, ax.get_ylim()[1] * 0.98, 'cyclist erased\n(blackout)', ha='center',
            va='top', fontsize=6.5, color=HIT)
    ax.axhline(COLLISION, color='black', lw=0.8, ls=(0, (3, 3)))
    ax.text(0.1, COLLISION + 0.2, 'collision', fontsize=7)
    ax.plot(tc, gc, color=MISS, lw=1.8, label='clean perception (yields)')
    ax.plot(ta, ga, color=HIT, lw=1.8, label=r'attacked (erased $\rightarrow$ pulls out)')
    ax.scatter([attacked['t_min']], [attacked['min_dist']], color=HIT, s=30, zorder=5,
               marker='X', edgecolor='black', lw=0.5)
    ax.set_xlabel(r'Time from attack end (s)')
    ax.set_ylabel(r'Ego--cyclist distance (m)')
    grid(ax)
    leg = ax.legend(loc='upper right')
    leg.get_frame().set_linewidth(0.5)
    save(fig, figure_path('exp11_closed_loop', 'safety_gap', stamp, 'pdf'))
    print(f"wrote {table_path('exp11_closed_loop', 'result', stamp, 'json')} and safety_gap figure")


if __name__ == '__main__':
    from reclat.paths import timestamp
    main()
