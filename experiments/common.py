"""Per-pair study protocol shared by F1, F2 and F3."""
import sys, os, time, json, itertools, platform, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import highspy
from pathledger import path_sweep, ledger, lp_counter
from pathledger.hlp import Solver, CONFIGS, make_solver, cfg_name, FEAS_TOL, Reformulated
from pathledger.face import point_face, FaceLA, face_range
from pathledger.ledger import ident_flags
from pathledger.comparators import (cube_eval, cube_shares, tornado, penalty_cube, refined_mc, ungated_path, extreme_cube,
                                    shapley_full, shapley_indicator, hybrids)

TAU = 1e-7


def env_info():
    import scipy, numpy
    cpu = ''
    try:
        cpu = [l for l in open('/proc/cpuinfo') if l.startswith('model name')][0].split(':')[1].strip()
    except Exception: pass
    return dict(python=platform.python_version(), highspy=highspy.__version__ if hasattr(highspy, '__version__') else '1.16.0',
                highs='1.16.0 (git f3f113d)', numpy=numpy.__version__, scipy=scipy.__version__, cpu=cpu, cores_used=1,
                threads=1, feas_tol=FEAS_TOL, platform=platform.platform(), mem_gb=round(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1e9, 1))


class NpEnc(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating,)): return None if not np.isfinite(o) else float(o)
        if isinstance(o, np.ndarray): return [self.default(v) if isinstance(v, (np.floating, np.integer)) else v for v in o.tolist()]
        if isinstance(o, (np.bool_,)): return bool(o)
        return super().default(o)


def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, np.ndarray): return clean(o.tolist())
    if isinstance(o, (np.floating, float)): return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.bool_,)): return bool(o)
    return o


def max_residual(sw):
    r = np.maximum(sw['E0'].res_id, sw['E1'].res_id)
    for I in sw['intervals']: r = np.maximum(r, I.res_id)
    return r


def sweep_record(sw, L, H, G):
    ints, bps = sw['intervals'], sw['breakpoints']
    rec = dict(status=sw['status'], N=len(ints), B=len(bps), time=sw['time'], lp_counts=sw['lp_counts'])
    rec['intervals'] = [dict(t0=I.t0, t1=I.t1, regular=bool(I.regular), face_dim=int(getattr(I, 'face_dim', -1)), res_reg=getattr(I, 'res_reg', None)) for I in ints]
    rec['breakpoints'] = [dict(t=b.t, relevant=b.relevant, tier=b.tier, tier1_legacy=getattr(b, 'tier1_legacy', None), push_legacy=None if getattr(b, 'push_legacy', None) is None else b.push_legacy.tolist(), J=None if not b.relevant else float(np.abs(b.J).max()), reason=b.reason, tier2_lps=b.tier2_lps, eps=b.eps, kink_nonzero=bool(b.kink_nonzero), kink=b.kink,
                               lam=getattr(b, 'lam', None), push_vs_kink=getattr(b, 'push_vs_kink', None),
                               push=None if b.push is None else (b.push / b.push.sum()).tolist()) for b in bps]
    rec['end_face_dim'] = [int(sw['E0'].face_dim), int(sw['E1'].face_dim)]
    mr = max_residual(sw)
    rec['maxres'] = mr.tolist()
    q = G.shape[1]
    items = {}
    for a, it in L['items'].items():
        items[a] = dict(shares=it['shares'].tolist(), total=it['total'], njoint=len(it['joint']), joint=[(l, v, c) for l, v, c in it['joint']][:20],
                        joint_share=it['joint_share'], exact_err=it['exact_err'], lam=[(t, l, J) for t, l, J in it['lam']],
                        abs_int=it['abs_int'], abs_split=it['abs_split'], abs_joint=it['abs_joint'])
    rec['items'] = items
    rec['pid'] = L['pid'].tolist(); rec['ident_ends'] = L['ends'].tolist(); rec['ident_intervals'] = L['on_int'].tolist()
    rec['finest'] = [H.finest_identifiable(a, L['pid']) for a in range(q)]
    rec['g0'] = sw['E0'].g.tolist(); rec['g1'] = sw['E1'].g.tolist()
    unc = np.zeros(q, bool)
    for X in [sw['E0'], sw['E1']] + list(ints): unc |= getattr(X, 'uncert', np.zeros(q, bool))
    rec['uncertified'] = unc.tolist()
    rec['n_marginal_points'] = int(sum(bool(getattr(getattr(X, 'pf', X), 'marginal', np.zeros(1, bool)).any()) for X in [sw['E0'], sw['E1']] + list(ints)))
    return rec


def ranging_check(lp, sw, G, idx_ind, n_int=3, tau=TAU, rtol=1e-6, seed=0):
    """Q2: row-space decision versus the 1+2 LP ranging test at the two ends and at up to n_int interval probe points."""
    rng = np.random.default_rng(seed)
    pts = [('E0', sw['E0'].th, sw['E0'].res_id), ('E1', sw['E1'].th, sw['E1'].res_id)]
    ints = sw['intervals']
    pick = rng.choice(len(ints), min(n_int, len(ints)), replace=False) if ints else []
    th0 = sw['E0'].th; D = sw['D']
    for j in pick: pts.append(('I%d' % j, th0 + ints[j].tprobe * D, ints[j].res_id))
    out = []; t0 = time.perf_counter(); nlp0 = lp_counter.total()
    for nm, th, res in pts:
        lo, hi = face_range(lp, th, G[:, idx_ind])
        x = Solver(lp, 'dual').solve(th).x
        val = G[:, idx_ind].T @ x
        scale = 1.0 + np.abs(G[:, idx_ind]).sum(0) * np.abs(x).max()      # natural scale of the indicator: ||g||_1 ||x||_inf
        rng_dec = (hi - lo) <= rtol * scale
        rs_dec = res[idx_ind] <= tau
        out.append(dict(point=nm, n=len(idx_ind), agree=int((rng_dec == rs_dec).sum()), rowspace_ident=int(rs_dec.sum()),
                        ranging_ident=int(rng_dec.sum()), disagree_idx=[int(idx_ind[q]) for q in np.nonzero(rng_dec != rs_dec)[0]][:20],
                        max_range_when_rs_ident=float(np.max(hi - lo, initial=0, where=rs_dec)) if rs_dec.any() else None,
                        min_range_when_rs_nonident=float(np.min(hi - lo, initial=np.inf, where=~rs_dec)) if (~rs_dec).any() else None))
    return dict(points=out, time=time.perf_counter() - t0, lps=lp_counter.total() - nlp0)


def invariance(lp, th0, th1, G, base_rec, variants, tau=TAU, time_limit=1800):
    """re-run the ledger with another internal solver configuration or on an equivalent reformulation and compare."""
    out = []
    for cfg, ref in variants:
        if ref is None:
            lpv = lp; Gv = G
        else:
            lpv = Reformulated(lp, ref, seed=77); Gv = G[lpv.colperm]
        t0 = time.perf_counter(); sw = path_sweep(lpv, th0, th1, Gv, tau=tau, time_limit=time_limit, config=cfg); L = ledger(sw, Gv, tau=tau)
        pid = L['pid']; same_pid = bool((pid == np.array(base_rec['pid'])).all())
        maxdiff = 0.0; maxrel = 0.0
        for a, it in L['items'].items():
            b = base_rec['items'].get(a)
            if b is None: continue
            d = float(np.abs(it['shares'] - np.array(b['shares'])).max()); maxdiff = max(maxdiff, d)
            maxrel = max(maxrel, d / max(1.0, abs(b['total'])))
        bps_v = [dict(t=b.t, tier=b.tier, J=float(np.abs(b.J).max())) for b in sw['breakpoints'] if b.relevant]
        bps_b = [dict(t=b_['t'], tier=b_['tier'], J=b_.get('J')) for b_ in base_rec['breakpoints'] if b_['relevant']]
        def status(lst, t): return [x['tier'] is not None for x in lst if abs(x['t'] - t) < 1e-6]
        diffJ = [x['J'] for x in bps_b if status(bps_v, x['t']) and status(bps_v, x['t'])[0] != (x['tier'] is not None)]
        diffJ += [x['J'] for x in bps_v if not status(bps_b, x['t'])]
        out.append(dict(variant=cfg + ('' if ref is None else '/' + ref), status=sw['status'], N=len(sw['intervals']), same_pid=same_pid,
                        n_bp=len(bps_v), n_uncert_variant=sum(x['tier'] is None for x in bps_v), cert_status_differs_J=diffJ,
                        n_pid=int(pid.sum()), max_share_diff=maxdiff, max_share_diff_rel=maxrel, time=time.perf_counter() - t0))
    return out


def comparators(lp, th0, th1, G, configs=CONFIGS, seed=0):
    """cube-indicator Shapley, tornado and end-to-end difference under every selection rule."""
    mv = th1 != th0; k = int(mv.sum())
    res = {}
    for cfg in configs:
        s = make_solver(lp, cfg, seed); t0 = time.perf_counter(); n0 = lp_counter.total()
        idx, V, cost = cube_eval(s, th0, th1, G, mv)
        sh, frac = cube_shares(V, k)
        oat, resid = tornado(V, k)
        res[cfg_name(cfg)] = dict(V=V, cost=cost, cube=sh, frac_valid_orders=frac, oat=oat, oat_resid=resid, e2e=V[-1] - V[0],
                                  n_infeasible=int(np.isnan(cost).sum()), time=time.perf_counter() - t0, lps=lp_counter.total() - n0)
    return res


def spread_stats(per_cfg, key, scale):
    """per indicator: largest range over configurations of any driver's share (k x q arrays) and the largest |change|."""
    A = np.stack([per_cfg[c][key] for c in per_cfg], 0)          # cfg x k x q
    if A.ndim == 2: A = A[:, None, :]
    rng_ = np.nanmax(A, 0) - np.nanmin(A, 0)
    spread = np.nanmax(rng_, 0)
    return spread


def hybrid_identifiability(lp, th0, th1, G, idx_ind, tau=TAU):
    """Q3: is each (path-identifiable) indicator identifiable at every solvable hybrid corner?"""
    mv = th1 != th0; idx, H = hybrids(th0, th1, mv)
    s = Solver(lp, 'dual', warm=False)
    nonid = np.zeros(len(idx_ind), int); infeas = 0; t0 = time.perf_counter()
    for m, th in enumerate(H):
        pf = point_face(lp, th, s)
        if pf.P is None: infeas += 1; continue
        la = FaceLA(lp, pf.P, pf.sol.cb, pf.sol.rb)
        res = la.rowspace_residual(G[:, idx_ind])
        nonid += (res > tau)
    return dict(n_hybrids=len(H), n_infeasible=infeas, n_nonident_at_some=int((nonid > 0).sum()), counts=nonid.tolist(), time=time.perf_counter() - t0)


def revert_values(V, mv_k, f1, f0):
    """undone fraction for reverting subset S (bitmask over moving drivers): (f(theta1) - f(theta^{N minus S})) / (f1 - f0)."""
    full = (1 << mv_k) - 1
    def undone(S, a): return (f1[a] - V[full ^ S, a]) / (f1[a] - f0[a])
    return undone


def revert_eval(V, k, shares_by_method, idx_ind, tol=1e-6):
    """Q5: for each indicator and method, undone fraction of the top-1 and top-2 drivers (ranked by share in the direction of
    the change) against the best subset of the same size."""
    full = (1 << k) - 1; out = []
    f0 = V[0]; f1 = V[full]
    for a in idx_ind:
        dlt = f1[a] - f0[a]
        if not np.isfinite(dlt) or abs(dlt) <= tol * max(1.0, abs(f1[a]), abs(f0[a])): continue
        def und(S):
            v = V[full ^ S, a]; return np.nan if np.isnan(v) else (f1[a] - v) / dlt
        best = {}
        for size in (1, 2):
            vals = [und(sum(1 << i for i in c)) for c in itertools.combinations(range(k), size)]
            best[size] = np.nanmax(vals) if not all(np.isnan(vals)) else np.nan
        row = dict(ind=int(a), change=float(dlt), best1=best[1], best2=best[2])
        for mname, sh in shares_by_method.items():
            s_ = sh[:, a]
            if np.isnan(s_).any(): row[mname] = None; continue
            order = np.argsort(-(s_ * np.sign(dlt)), kind='stable')
            u1 = und(1 << order[0]); u2 = und((1 << order[0]) | (1 << order[1]))
            row[mname] = dict(top1=u1, top2=u2, regret1=best[1] - u1 if np.isfinite(u1) else None, regret2=best[2] - u2 if np.isfinite(u2) else None)
        out.append(row)
    return out
