"""hybrid-cube Shapley value with canonical (solver-independent) selections from the optimal face
(lexicographic minimum, analytic centre, range midpoint; pathledger/canonical.py), run on the reporting pairs, under several
solver configurations and equivalent reformulations.  Path-identifiability flags and the solver-cube spread are read from the
recorded reporting run of the same pair (--base), after checking that the rebuilt instance reproduces its end values.
usage: python run_canonical.py --family f1|f3|f2 --base RESULTS.json [--cases ...] [--seeds ...] --out FILE
       [--variants dual primal dual/perm+scale dual/redundant] [--rules lex centre mid] [--variant_rules SPEC]"""
import sys, os, argparse, json, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from experiments.common import env_info, clean, TAU
from pathledger.hlp import Solver, Reformulated
from pathledger.canonical import canonical_cube
from pathledger.comparators import cube_shares

REF_SEED = 77          # same reformulation seed as the invariance re-runs of the reporting protocol


def build_pair(family, case, seed):
    if family == 'f1':
        from instances.pglib_dc import instance
        r = instance(case, seed)
        if r is None: return None
        lp, th0, th1, G, H, info = r
        return lp, th0, th1, G, H
    if family == 'f3':
        from instances.netgen import problems40, generate, build_lp, ranges_for, indicators
        P = problems40(); sd, parms = P[int(case)]
        net = generate(sd, int(case), parms); lp = build_lp(net, k_cost=2, name='netgen%s' % case)
        R = ranges_for(lp.meta['drivers']); rng = np.random.default_rng(seed)
        s = Solver(lp, 'dual'); th0 = np.zeros(lp.k)
        for _ in range(50):
            th1 = np.array([rng.uniform(*rr) for rr in R])
            if s.solve(th1).x is not None: break
        else:
            return None
        G, H = indicators(lp, s.solve(th0).x, s.solve(th1).x, n_arcs=150, seed=seed)
        return lp, th0, th1, G, H
    if family == 'f2':
        from instances.germany import build, hierarchy, year_theta
        lp = build(days=24, blocks=4); G, H = hierarchy(lp)
        return lp, year_theta(2021), year_theta(2022), G, H
    raise ValueError(family)


def base_records(family, path):
    d = json.load(open(path))
    if family == 'f2':
        r = d['record']; r['levels'] = d['levels']; r['names'] = d['names']; r['parent'] = d['parent']
        return {('2021-2022', None): r}
    return {(str(r['meta'].get('case')), r['meta'].get('seed')): r for r in d['records'] if not r.get('unsolved') and 'sweep' in r}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--family', required=True); ap.add_argument('--base', nargs='+', required=True)
    ap.add_argument('--cases', nargs='*', default=None); ap.add_argument('--seeds', nargs='*', type=int, default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--variants', nargs='+', default=['dual', 'primal', 'dual/perm+scale', 'dual/redundant'])
    ap.add_argument('--rules', nargs='+', default=['lex', 'centre', 'mid'])
    ap.add_argument('--variant_rules', nargs='*', default=[], help='VARIANT=rule,rule overrides, e.g. dual/redundant=lex,centre')
    ap.add_argument('--max_cols', type=int, default=None, help='skip pairs whose LP has more columns (reported as skipped)')
    a = ap.parse_args()
    vr = {s.split('=')[0]: s.split('=')[1].split(',') for s in a.variant_rules}
    base = {}
    for p in a.base: base.update(base_records(a.family, p))
    keys = sorted(base, key=lambda kk: (kk[0].zfill(12), kk[1] or 0))
    if a.cases: keys = [kk for kk in keys if kk[0] in a.cases]
    if a.seeds: keys = [kk for kk in keys if kk[1] in a.seeds]
    out = dict(env=env_info(), family=a.family, base=a.base, variants=a.variants, rules=a.rules, variant_rules=vr, tau=TAU,
               ref_seed=REF_SEED, records=[])
    for case, seed in keys:
        T0 = time.perf_counter(); b = base[(case, seed)]
        if a.max_cols and b['size']['cols'] > a.max_cols:
            out['records'].append(dict(case=case, seed=seed, skipped='more than %d columns' % a.max_cols)); continue
        lp, th0, th1, G, H = build_pair(a.family, case if a.family != 'f2' else None, seed)
        pid = np.array(b['sweep']['pid'], bool); g0 = np.array(b['sweep']['g0'], float); g1 = np.array(b['sweep']['g1'], float)
        x0 = Solver(lp, 'dual').solve(th0).x; x1 = Solver(lp, 'dual').solve(th1).x
        chk = float(max(np.abs((G.T @ x0 - g0)[pid]).max(initial=0) / (1 + np.abs(g0).max()),
                        np.abs((G.T @ x1 - g1)[pid]).max(initial=0) / (1 + np.abs(g1).max())))
        assert G.shape[1] == len(pid) and chk < 1e-6, ('instance does not reproduce the reporting run', case, seed, chk)
        k = int((th1 != th0).sum()); order = list(range(G.shape[1]))          # fixed indicator order: data order of the hierarchy list
        rec = dict(case=case, seed=seed, size=lp.size(), k=k, names=b['names'], levels=b['levels'], pid=pid, reproduce_check=chk,
                   solver_cube_spread=b['spread']['cube'], solver_e2e_absmax=b['e2e_absmax'], g0=g0, g1=g1,
                   ledger_shares={str(kk): v['shares'] for kk, v in b['sweep']['items'].items()},
                   solver_cube_dual=b['comp']['dual']['cube'], n_infeasible_solver=b['comp']['dual']['n_infeasible'], variants={})
        for v in a.variants:
            cfg, _, ref = v.partition('/')
            rules = vr.get(v, a.rules)
            if ref:
                lpv = Reformulated(lp, ref, seed=REF_SEED); Gv = G[lpv.colperm]
            else:
                lpv, Gv = lp, G
            t0 = time.perf_counter()
            Vs, diag = canonical_cube(lpv, th0, th1, Gv, order, rules=rules, solver=Solver(lpv, cfg), tau=TAU)
            res = {}
            for r_, V in Vs.items():
                sh, frac = cube_shares(V, k)
                res[r_] = dict(shares=sh, frac_valid_orders=frac, e2e=V[-1] - V[0], v0=V[0], v1=V[-1])
            cen = diag['centre']
            # tie_dependent_evals: number of (hybrid, indicator) pairs at which the indicator varies on the optimal face
            # (row-space residual > tau), i.e. evaluations whose value the canonical rule decides.  It depends only on the
            # face, so it is the same for every solver configuration and formulation.  It is NOT a failure count; failures
            # are in fail (per rule) and centre_not_converged.  Older outputs call it n_vary_total.
            dsum = dict(n_infeasible=diag['n_infeasible'], tie_dependent_max_per_hybrid=max([x for x in diag['n_vary'] if x is not None], default=0),
                        tie_dependent_evals=sum(x for x in diag['n_vary'] if x is not None), lex_relaxed=diag['lex_relaxed'], lps=diag['lps'], time=diag['time'], fail=diag['fail'],
                        face_time=diag['face_time'],
                        centre_max_dec2=max([c.get('dec2', 0) for c in cen if c.get('flag') != 'fixed'], default=None),
                        centre_max_res=max([c.get('res', 0) for c in cen if c.get('flag') != 'fixed'], default=None),
                        centre_not_converged=sum(1 for c in cen if c.get('flag') not in ('converged', 'fixed')),
                        centre_max_it=max([c.get('it', 0) for c in cen], default=0))
            rec['variants'][v] = dict(rules=res, diag=dsum, time=time.perf_counter() - t0)
        rec['wall'] = time.perf_counter() - T0
        out['records'].append(clean(rec))
        print(case, seed, 'done', round(rec['wall'], 1), 'tie-dependent evaluations:', {v: rec['variants'][v]['diag']['tie_dependent_evals'] for v in rec['variants']},
              'rule failures:', {v: rec['variants'][v]['diag']['fail'] for v in rec['variants']}, flush=True)
        json.dump(clean(out), open(a.out, 'w'))
    json.dump(clean(out), open(a.out, 'w'))


if __name__ == '__main__':
    main()
