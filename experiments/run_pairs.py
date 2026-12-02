"""Run the study protocol on a list of scenario pairs of one family and write one JSON.
usage: python run_pairs.py --family f1|f3 --cases ... --seeds ... --out FILE [--light]"""
import sys, os, argparse, json, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from experiments.common import *
from pathledger.hlp import CONFIGS, cfg_name


def protocol(lp, th0, th1, G, H, opts, meta):
    rec = dict(meta=meta, size=lp.size()); lp_counter.reset(); T0 = time.perf_counter()
    sw = path_sweep(lp, th0, th1, G, tau=TAU, time_limit=opts.get('time_limit', 3600), eps_seq=[1e-2 * 0.5 ** j for j in range(opts.get('n_eps', 12))])
    if sw['status'] not in ('ok',):
        rec['sweep'] = dict(status=sw['status']); rec['unsolved'] = True
        if 'intervals' not in sw: return rec
    L = ledger(sw, G, tau=TAU)
    rec['sweep'] = sweep_record(sw, L, H, G)
    rec['levels'] = H.levels; rec['names'] = H.names; rec['parent'] = H.parent
    # merging windows for simultaneous breakpoints
    rec['merge'] = {}
    for dl in opts.get('deltas', [1e-6, 1e-4, 1e-3, 1e-2]):
        Ld = ledger(sw, G, tau=TAU, delta=dl)
        rec['merge'][str(dl)] = {a: dict(js=it['joint_share'], shares=it['shares'].tolist()) for a, it in Ld['items'].items()
                                 if H.levels[a] != 'unit'}
    rec['lp_path'] = lp_counter.snapshot(); rec['time_path'] = time.perf_counter() - T0
    q = G.shape[1]; levels = np.array(H.levels)
    # Q2 ranging check
    if opts.get('ranging', True):
        idx = np.arange(q)
        if q > opts.get('rng_max', 80):
            rng = np.random.default_rng(1)
            nonpid = np.nonzero(~L['pid'])[0]; pidi = np.nonzero(L['pid'])[0]
            idx = np.sort(np.r_[nonpid[:40], rng.choice(pidi, min(len(pidi), opts.get('rng_max', 80) - min(40, len(nonpid))), replace=False)]).astype(int)
        rec['ranging'] = ranging_check(lp, sw, G, idx)
    # invariance of the ledger across internal solver configuration and reformulation
    if opts.get('invariance'):
        rec['invariance'] = invariance(lp, th0, th1, G, rec['sweep'], opts['invariance'], time_limit=opts.get('time_limit', 3600))
    # comparators
    cfgs = opts.get('configs', CONFIGS)
    lp_counter.reset(); t0 = time.perf_counter()
    comp = comparators(lp, th0, th1, G, cfgs)
    rec['lp_cube_all_configs'] = lp_counter.snapshot(); rec['time_cube_all_configs'] = time.perf_counter() - t0
    k = int((th1 != th0).sum())
    rec['comp'] = {c: dict(cube=v['cube'], frac_valid_orders=v['frac_valid_orders'], oat=v['oat'], oat_resid=v['oat_resid'], e2e=v['e2e'],
                           n_infeasible=v['n_infeasible'], time=v['time'], lps=v['lps'], cost_cube=(shapley_full(v['cost'], k) if not np.isnan(v['cost']).any() else shapley_indicator(v['cost'], k)[0]))
                   for c, v in comp.items()}
    rec['spread'] = dict(cube=spread_stats(comp, 'cube', None), oat=spread_stats(comp, 'oat', None), e2e=spread_stats(comp, 'e2e', None))
    rec['e2e_absmax'] = np.nanmax(np.abs(np.stack([comp[c]['e2e'] for c in comp])), 0)
    V0 = comp[cfg_name(cfgs[0])]['V']
    rec['cube_values_default'] = V0
    # ungated path formula (ablation A1) under a few selection rules
    if opts.get('ungated'):
        res = {}
        for cfg in opts['ungated']:
            s = make_solver(lp, cfg); t0 = time.perf_counter()
            sh, resid, tot, ns = ungated_path(s, sw, G)
            res[cfg_name(cfg)] = dict(shares=sh, resid=resid, total=tot, solves=ns, time=time.perf_counter() - t0)
        rec['ungated'] = res
        A = np.stack([res[c]['shares'] for c in res]); rec['spread']['ungated'] = np.nanmax(np.nanmax(A, 0) - np.nanmin(A, 0), 0)
    # refined grid Monte Carlo under a few selection rules
    if opts.get('refined'):
        res = {}
        m, walks = opts['refined_m'], opts['refined_walks']
        for cfg in opts['refined']:
            s = make_solver(lp, cfg); t0 = time.perf_counter()
            sh, se, npts = refined_mc(s, th0, th1, G, th1 != th0, m, walks, seed=3)
            res[cfg_name(cfg)] = dict(shares=sh, se=se, points=npts, time=time.perf_counter() - t0)
        rec['refined'] = res
        A = np.stack([res[c]['shares'] for c in res]); rec['spread']['refined'] = np.nanmax(np.nanmax(A, 0) - np.nanmin(A, 0), 0)
    # extreme selections (bound on the cube spread) for a sample of unit indicators
    if opts.get('n_extreme', 0):
        units = np.nonzero(levels == 'unit')[0]
        rng = np.random.default_rng(5)
        # prefer units whose cube shares already move across configurations, then non-identifiable ones, then a random fill
        order = list(units[np.argsort(-rec['spread']['cube'][units])])
        pick = order[:opts['n_extreme']]
        ext = {}
        for a in pick:
            vmin = extreme_cube(lp, th0, th1, G[:, a], th1 != th0, 1); vmax = extreme_cube(lp, th0, th1, G[:, a], th1 != th0, -1)
            smin, _ = cube_shares(vmin[:, None], k); smax, _ = cube_shares(vmax[:, None], k)
            ext[int(a)] = dict(min=smin[:, 0], max=smax[:, 0], spread=float(np.nanmax(np.abs(smax[:, 0] - smin[:, 0]))),
                               e2e_min=float(vmin[-1] - vmin[0]), e2e_max=float(vmax[-1] - vmax[0]))
        rec['extreme'] = ext
    # Q3 identifiability at hybrids for path-identifiable unit and technology-level indicators
    if opts.get('hybrid_ident', True):
        pidi = np.nonzero(L['pid'] & (levels != 'system'))[0]
        if len(pidi): rec['hybrid_ident'] = dict(idx=pidi, **hybrid_identifiability(lp, th0, th1, G, pidi))
    # penalty completion drift (only where a hybrid is infeasible)
    if any(v['n_infeasible'] > 0 for v in comp.values()) and opts.get('penalty', True):
        cmax = float(np.abs(lp.c(th0)).max()); Ms = [cmax * f for f in (1e2, 1e4, 1e6, 1e8)]
        pc = penalty_cube(lp, th0, th1, G, th1 != th0, Ms)
        rec['penalty'] = [dict(M=p['M'], cost_shares=p['cost_shares'], cost_np_shares=p['cost_np_shares'], n_violated=p['n_violated'],
                               max_violation=p['max_violation']) for p in pc]
    # Q5 revert-and-re-solve on path-identifiable non-unit nodes and on path-identifiable units
    ledger_sh = np.full((k, q), np.nan)
    mvi = np.nonzero(th1 != th0)[0]
    for a, it in L['items'].items(): ledger_sh[:, a] = it['shares'][mvi]
    methods = dict(ledger=ledger_sh, cube=comp[cfg_name(cfgs[0])]['cube'], tornado=comp[cfg_name(cfgs[0])]['oat'])
    if opts.get('ungated'): methods['ungated'] = rec['ungated'][cfg_name(opts['ungated'][0])]['shares'][mvi]
    if opts.get('refined'): methods['refined'] = rec['refined'][cfg_name(opts['refined'][0])]['shares']
    pidi = np.nonzero(L['pid'])[0]
    rec['revert'] = revert_eval(V0, k, methods, pidi)
    # outcome robustness: the same method rankings, outcomes and oracle evaluated on the plans of every
    # solver configuration at the reverted hybrids, and the hybrid-identifiable subset (outcome independent of selection)
    rec['cube_values_by_cfg'] = {c: v['V'] for c, v in comp.items()}
    rec['revert_by_cfg'] = {c: revert_eval(v['V'], k, methods, pidi) for c, v in comp.items()}
    if 'hybrid_ident' in rec:
        hi = rec['hybrid_ident']; rec['hybrid_ident_mask'] = [int(a_) for a_, c_ in zip(hi['idx'], hi['counts']) if c_ == 0]
    rec['time_total'] = time.perf_counter() - T0
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--family', required=True); ap.add_argument('--cases', nargs='+', required=True)
    ap.add_argument('--seeds', nargs='+', type=int, required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--light', action='store_true'); ap.add_argument('--k_cost', type=int, default=2)
    ap.add_argument('--n_arcs', type=int, default=150); ap.add_argument('--scal', action='store_true'); ap.add_argument('--n_eps', type=int, default=12)
    a = ap.parse_args()
    out = dict(env=env_info(), family=a.family, cases=a.cases, seeds=a.seeds, tau=TAU, records=[])
    for case in a.cases:
        for seed in a.seeds:
            t0 = time.perf_counter()
            if a.family == 'f1':
                from instances.pglib_dc import instance
                r = instance(case, seed)
                if r is None: out['records'].append(dict(meta=dict(case=case, seed=seed), unsolved=True, reason='no feasible theta1')); continue
                lp, th0, th1, G, H, info = r
                n = lp.n
                big = n > 4000
                opts = dict(invariance=[('primal', None), ('dual', 'perm+scale'), ('dual', 'redundant')] if not big else [('dual', 'perm+scale')],
                            ungated=[('dual', None), ('ipm', None)] if not big else None,
                            refined=[('dual', None), ('ipm', None)] if n < 700 else None, refined_m=10, refined_walks=20,
                            n_extreme=10 if not big else 4, rng_max=80 if not big else 40)
                meta = dict(case=case, seed=seed, **info)
            elif a.family == 'f3':
                from instances.netgen import problems40, generate, build_lp, ranges_for, indicators
                P = problems40(); sd, parms = P[int(case)]
                net = generate(sd, int(case), parms); lp = build_lp(net, k_cost=a.k_cost, name='netgen%s' % case)
                drivers = lp.meta['drivers']; R = ranges_for(drivers); rng = np.random.default_rng(seed)
                s = Solver(lp, 'dual'); th0 = np.zeros(lp.k); redraw = 0
                for _ in range(50):
                    th1 = np.array([rng.uniform(*rr) for rr in R])
                    if s.solve(th1).x is not None: break
                    redraw += 1
                else:
                    out['records'].append(dict(meta=dict(case=case, seed=seed), unsolved=True, reason='no feasible theta1')); continue
                x0 = s.solve(th0).x; x1 = s.solve(th1).x
                G, H = indicators(lp, x0, x1, n_arcs=a.n_arcs, seed=seed)
                big = lp.n > 6000
                opts = dict(invariance=[('dual', 'perm+scale')] if not big else None, ungated=None,
                            refined=[('dual', None), ('ipm', None)] if lp.n < 1500 and not a.light else None, refined_m=10, refined_walks=10,
                            n_extreme=5 if not big else 0, rng_max=60, configs=CONFIGS if not big else [CONFIGS[0], CONFIGS[2], CONFIGS[4]])
                meta = dict(case=case, seed=seed, drivers=drivers, th1=th1.tolist(), redraw=redraw, nodes=lp.meta['nodes'], arcs=lp.meta['arcs'])
            if a.light:
                opts.update(invariance=None, ungated=None, refined=None, n_extreme=0)
            opts['n_eps'] = a.n_eps
            if a.scal:
                opts.update(invariance=None, ungated=None, refined=None, n_extreme=0, ranging=False, hybrid_ident=False, penalty=False,
                            configs=[CONFIGS[0]], deltas=[])
            try:
                rec = protocol(lp, th0, th1, G, H, opts, meta)
                if a.family == 'f3':
                    from instances.netgen import bridge_ident
                    # graph rule for network models: bridge criterion versus the row-space test on arc indicators, at theta1
                    from pathledger.face import point_face, FaceLA
                    pf = point_face(lp, th1, Solver(lp, 'dual'))
                    arcs_i = [a_ for a_ in range(G.shape[1]) if H.levels[a_] == 'unit']
                    arc_ids = [int(H.names[a_][1:]) for a_ in arcs_i]
                    br = bridge_ident(lp, pf.P, arc_ids)
                    la = FaceLA(lp, pf.P, pf.sol.cb, pf.sol.rb); rs = la.rowspace_residual(G[:, arcs_i]) <= TAU
                    rec['bridge_check'] = dict(n=len(arcs_i), agree=int((br == rs).sum()), bridge_ident=int(br.sum()), rowspace_ident=int(rs.sum()))
            except Exception as ex:
                import traceback; traceback.print_exc()
                rec = dict(meta=meta, unsolved=True, reason='error: %s' % ex)
            rec['wall'] = time.perf_counter() - t0
            out['records'].append(clean(rec))
            print(case, seed, 'done', round(rec['wall'], 1), rec.get('sweep', {}).get('N'), flush=True)
            json.dump(clean(out), open(a.out, 'w'))
    json.dump(clean(out), open(a.out, 'w'))


if __name__ == '__main__':
    main()
