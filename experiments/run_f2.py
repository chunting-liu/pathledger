"""F2: German 2021 -> 2022 plan change (main), tuning pair 2019 -> 2021, robustness (days), path and driver-count sensitivity,
counterfactual price pair and regime map.  usage: python run_f2.py --part main|tuning|robust|paths|kdrivers|counterfactual --out F"""
import sys, os, argparse, json, time, itertools, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from experiments.common import *
from experiments.run_pairs import protocol
from instances.germany import build, hierarchy, year_theta, DRIVERS
from pathledger.hlp import CONFIGS, ParamLP


def polyline(lp, verts, G, tau=TAU):
    """ledger along a monotone polyline through verts (list of theta); shares summed over segments; pid on every segment."""
    tot = None; pid = None; N = 0; lps = 0; js_num = None; js_den = None
    for a_, b_ in zip(verts[:-1], verts[1:]):
        if np.allclose(a_, b_): continue
        lp_counter.reset()
        sw = path_sweep(lp, a_, b_, G, tau=tau); L = ledger(sw, G, tau=tau); N += len(sw['intervals']); lps += lp_counter.total()
        pid = L['pid'] if pid is None else (pid & L['pid'])
        sh = np.full((lp.k, G.shape[1]), np.nan)
        num = np.zeros(G.shape[1]); den = np.zeros(G.shape[1])
        for a, it in L['items'].items():
            sh[:, a] = it['shares']; num[a] = it['abs_joint']; den[a] = it['abs_int'] + it['abs_split'] + it['abs_joint']
        tot = sh if tot is None else tot + sh
        js_num = num if js_num is None else js_num + num; js_den = den if js_den is None else js_den + den
    return tot, pid, N, lps, np.where(js_den > 0, js_num / np.maximum(js_den, 1e-300), 0.0)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--part', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--days', type=int, default=24); ap.add_argument('--blocks', type=int, default=4)
    ap.add_argument('--pair', default='2122', help='2122: 2021 -> 2022; 2223: 2022 -> 2023')
    a = ap.parse_args()
    out = dict(env=env_info(), part=a.part, drivers=DRIVERS, tau=TAU)
    lp = build(days=a.days, blocks=a.blocks, unit_specific=(a.part == 'unitcost'), pair=a.pair); G, H = hierarchy(lp)
    out['size'] = lp.size(); out['names'] = H.names; out['levels'] = H.levels; out['parent'] = H.parent
    th21, th22, th19 = year_theta(2021), year_theta(2022), year_theta(2019)
    out['theta'] = {2019: th19, 2021: th21, 2022: th22}
    out['model'] = dict(ef_th=lp.meta['ef_th'], vom=lp.meta['vom'], dea=lp.meta['dea'], inv_cap_mw=lp.meta['inv_cap_mw'], rate=lp.meta['rate'],
                        rep_weights=lp.meta['rep']['weights'], rep_days=lp.meta['rep']['reps'], peak_ratio=lp.meta['rep']['check_load_peak_ratio'],
                        fleet=lp.meta['fleet'].to_dict('list'))
    if a.pair == '2223':
        th21, th22 = year_theta(2022, '2223'), year_theta(2023, '2223')      # old, new of the second pair
        out['theta'] = {2022: th21, 2023: th22}; out['pair'] = '2022-2023'
    if a.part == 'main':
        opts = dict(invariance=[('dual', 'perm+scale'), ('dual', 'redundant')], ungated=[('dual', None), ('ipm', None)],
                    refined=[('dual', None), ('ipm', None)], refined_m=6, refined_walks=12, n_extreme=6, rng_max=60)
        out['record'] = protocol(lp, th21, th22, G, H, opts, dict(pair='2021-2022' if a.pair == '2122' else '2022-2023'))
    elif a.part == 'tuning':
        opts = dict(invariance=None, ungated=None, refined=None, n_extreme=0, rng_max=40, hybrid_ident=False)
        out['record'] = protocol(lp, th19, th21, G, H, opts, dict(pair='2019-2021'))
    elif a.part == 'unitcost':
        # unit-specific efficiencies (plant list, small deterministic perturbation) instead of class means
        opts = dict(invariance=None, ungated=None, refined=None, n_extreme=0, ranging=False, hybrid_ident=False, configs=[CONFIGS[0], CONFIGS[2]])
        out['record'] = protocol(lp, th21, th22, G, H, opts, dict(pair='2021-2022', unit_specific=True))
    elif a.part == 'robust':
        opts = dict(invariance=None, ungated=None, refined=None, n_extreme=0, ranging=False, hybrid_ident=False, configs=[CONFIGS[0], CONFIGS[2]])
        out['record'] = protocol(lp, th21, th22, G, H, opts, dict(pair='2021-2022', days=a.days, blocks=a.blocks))
    elif a.part == 'paths':
        # straight path versus block-sequential paths (every order of three driver blocks) and random monotone polylines
        blocks_ = [[0, 1, 2], [3, 4, 5], [6]]
        res = []
        sh, pid, N, lps, js = polyline(lp, [th21, th22], G); res.append(dict(path='straight', shares=sh, pid=pid, N=N, lps=lps, js=js))
        for order in itertools.permutations(range(3)):
            verts = [th21.copy()]; cur = th21.copy()
            for bi in order:
                cur = cur.copy(); cur[blocks_[bi]] = th22[blocks_[bi]]; verts.append(cur)
            sh, pid, N, lps, js = polyline(lp, verts, G); res.append(dict(path='blocks' + ''.join(map(str, order)), shares=sh, pid=pid, N=N, lps=lps, js=js))
        rng = np.random.default_rng(11)
        for r_ in range(3):
            u = np.sort(rng.uniform(0, 1, (2, lp.k)), axis=0)       # two interior vertices, monotone in every driver
            verts = [th21] + [th21 + u[j] * (th22 - th21) for j in range(2)] + [th22]
            sh, pid, N, lps, js = polyline(lp, verts, G); res.append(dict(path='random%d' % r_, shares=sh, pid=pid, N=N, lps=lps, js=js))
        out['paths'] = res
    elif a.part == 'kdrivers':
        # split the demand driver by season (2 and 4 groups of representative days): k = 8 and 10; ledger additivity and LP counts
        T = lp.meta['T']; blocks = a.blocks; reps = np.array(lp.meta['rep']['reps'])
        month = (reps * 12) // 365
        res = []
        for ng_, grp in ((1, np.zeros(len(reps), int)), (2, (month >= 3) & (month <= 8)), (4, month // 3)):
            grp = np.asarray(grp, int); groups = sorted(set(grp.tolist()))
            dcol = lp.B[:, 3]; newB = [lp.B[:, i] for i in range(lp.k) if i != 3]; newC = [lp.C[:, i] for i in range(lp.k) if i != 3]
            names = [d for i, d in enumerate(DRIVERS) if i != 3]
            slice_grp = np.repeat(grp, blocks)
            for g_ in groups:
                v = np.zeros(lp.r); v[:T] = np.where(slice_grp == g_, dcol[:T], 0.0); newB.append(v); newC.append(np.zeros(lp.n)); names.append('demand_g%d' % g_)
            lpk = ParamLP(lp.A, lp.b0, np.column_stack(newB), lp.c0, np.column_stack(newC), name='germany_k%d' % (6 + len(groups)))
            t0k = np.r_[np.delete(th21, 3), np.full(len(groups), th21[3])]; t1k = np.r_[np.delete(th22, 3), np.full(len(groups), th22[3])]
            lp_counter.reset(); t0 = time.perf_counter()
            sw = path_sweep(lpk, t0k, t1k, G); L = ledger(sw, G)
            tp = time.perf_counter() - t0; lpp = lp_counter.snapshot()
            lp_counter.reset(); t0 = time.perf_counter()
            idx, V, cost = cube_eval(Solver(lpk, 'dual'), t0k, t1k, G, t1k != t0k)
            tc = time.perf_counter() - t0; lpc = lp_counter.total()
            sh = {a_: it['shares'] for a_, it in L['items'].items()}
            res.append(dict(k=lpk.k, names=names, N=len(sw['intervals']), lp_path=lpp, time_path=tp, lp_cube=lpc, time_cube=tc,
                            pid=L['pid'], shares=sh, js={a_: it['joint_share'] for a_, it in L['items'].items()},
                            tiers=[b.tier for b in sw['breakpoints'] if b.relevant]))
        out['kdrivers'] = res
    elif a.part == 'counterfactual':
        coal = H.names.index('Coal (lignite + hard coal)')
        s = Solver(lp, 'dual')
        coal21 = float(G[:, coal] @ s.solve(th21).x); coal22 = float(G[:, coal] @ s.solve(th22).x)
        gas = np.linspace(th19[0], th22[0], 31); co2 = np.linspace(th19[2], 2 * th22[2], 31)   # 2019 level to 2022 (gas), up to twice 2022 (carbon)
        grid = np.zeros((len(gas), len(co2))); gasE = np.zeros_like(grid); hcE = np.zeros_like(grid)
        ig = H.names.index('Natural gas'); ih = H.names.index('Hard coal'); il = H.names.index('Lignite')
        for i, pg in enumerate(gas):
            for j, pc in enumerate(co2):
                th = th22.copy(); th[0] = pg; th[2] = pc; x = s.solve(th).x
                grid[i, j] = G[:, coal] @ x; gasE[i, j] = G[:, ig] @ x; hcE[i, j] = G[:, ih] @ x
        sg = th22[0] - th21[0]; sc = th22[2] - th21[2]
        best = None
        for i, pg in enumerate(gas):
            for j, pc in enumerate(co2):
                if grid[i, j] <= coal21 + 1e-6 * abs(coal21):
                    d = np.hypot((pg - th22[0]) / sg, (pc - th22[2]) / sc)
                    if best is None or d < best[0]: best = (d, pg, pc)
        cf = None
        if best is not None:
            # refine along the segment from the 2022 point to the best grid point (bisection on coal <= coal21)
            lo, hi = 0.0, 1.0
            def val(lmb):
                th = th22.copy(); th[0] = th22[0] + lmb * (best[1] - th22[0]); th[2] = th22[2] + lmb * (best[2] - th22[2]); return G[:, coal] @ s.solve(th).x
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                if val(mid) <= coal21 + 1e-6 * abs(coal21): hi = mid
                else: lo = mid
            # the bisection ends on the region boundary, where the plan is tied (coal not identifiable there); the reported
            # counterfactual is taken a step of 1e-3 (in the line parameter) inside the region where coal <= its 2021 level
            hb = hi; hi = min(1.0, hi + 1e-3)
            thc = th22.copy(); thc[0] = th22[0] + hi * (best[1] - th22[0]); thc[2] = th22[2] + hi * (best[2] - th22[2])
            lp_counter.reset(); sw = path_sweep(lp, th22, thc, G); L = ledger(sw, G)
            items = {H.names[a_]: dict(shares=it['shares'][[0, 2]], total=it['total'], js=it['joint_share'], njoint=len(it['joint']))
                     for a_, it in L['items'].items() if H.levels[a_] != 'unit'}
            idx, V, cost = cube_eval(Solver(lp, 'dual'), th22, thc, G, thc != th22)
            csh, frac = cube_shares(V, int((thc != th22).sum()))
            cube_items = {H.names[a_]: csh[:, a_] for a_ in range(G.shape[1]) if H.levels[a_] != 'unit'}
            cf = dict(theta=thc, gas=thc[0], carbon=thc[2], dist=best[0] * hi, boundary_lambda=hb, lambda_used=hi, coal_cf=float(val(hi)), ledger=items, cube=cube_items,
                      breakpoints=[dict(t=b.t, tier=b.tier, reason=b.reason, push=None if b.push is None else (b.push / b.push.sum())[[0, 2]], lam=getattr(b, 'lam', None)) for b in sw['breakpoints']],
                      N=len(sw['intervals']), pid_units=int(L['pid'][np.array(H.levels) == 'unit'].sum()), lps=lp_counter.total())
        out['counterfactual'] = dict(coal21=coal21, coal22=coal22, gas_grid=gas, co2_grid=co2, coal=grid, gas_energy=gasE, hardcoal_energy=hcE,
                                     result=cf, best_grid=best)
    json.dump(clean(out), open(a.out, 'w'))


if __name__ == '__main__':
    main()
