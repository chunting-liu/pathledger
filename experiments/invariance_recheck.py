"""Re-check of the reformulation invariance of the ledger with the SAME epsilon sequence (12 halvings) for the base run and
the variant (the first reporting runs used 12 halvings for the base sweep but the earlier 8-halving default for the variant
sweeps, so breakpoints certified only at the finer steps became joint items in the variant).  usage: --pairs f3:35:102 ..."""
import sys, os, json, time, argparse, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from experiments.common import env_info, clean, TAU
from pathledger import path_sweep, ledger
from pathledger.hlp import Solver, Reformulated
EPS = [1e-2 * 0.5 ** j for j in range(12)]


def build(fam, case, seed):
    if fam == 'f1':
        from instances.pglib_dc import instance
        lp, th0, th1, G, H, info = instance(case, int(seed)); return lp, th0, th1, G, H
    from instances.netgen import problems40, generate, build_lp, ranges_for, indicators
    P = problems40(); sd, parms = P[int(case)]; net = generate(sd, int(case), parms); lp = build_lp(net, name='netgen%s' % case)
    R = ranges_for(lp.meta['drivers']); rng = np.random.default_rng(int(seed)); s = Solver(lp, 'dual'); th0 = np.zeros(lp.k)
    for _ in range(50):
        th1 = np.array([rng.uniform(*rr) for rr in R])
        if s.solve(th1).x is not None: break
    x0 = s.solve(th0).x; x1 = s.solve(th1).x; G, H = indicators(lp, x0, x1, n_arcs=150, seed=int(seed)); return lp, th0, th1, G, H


ap = argparse.ArgumentParser(); ap.add_argument('--pairs', nargs='+', required=True); ap.add_argument('--out', required=True)
a = ap.parse_args(); out = dict(env=env_info(), eps=EPS, records=[])
for p in a.pairs:
    fam, case, seed = p.split(':'); t0 = time.perf_counter()
    lp, th0, th1, G, H = build(fam, case, seed)
    sw = path_sweep(lp, th0, th1, G, eps_seq=EPS); L = ledger(sw, G)
    res = []
    for cfg, ref in (('dual', 'perm+scale'), ('dual', 'redundant'), ('primal', None)):
        if ref is None: lpv, Gv = lp, G
        else: lpv = Reformulated(lp, ref, seed=77); Gv = G[lpv.colperm]
        sw2 = path_sweep(lpv, th0, th1, Gv, eps_seq=EPS, config=cfg); L2 = ledger(sw2, Gv)
        dmax = 0.0; drel = 0.0; dlev = 0.0
        for k_, it in L['items'].items():
            if k_ not in L2['items']: continue
            d = float(np.abs(it['shares'] - L2['items'][k_]['shares']).max()); dmax = max(dmax, d)
            drel = max(drel, d / max(1.0, abs(it['total'])))
            lev = max(1.0, abs(sw['E0'].g[k_]), abs(sw['E1'].g[k_])); dlev = max(dlev, d / lev)
        res.append(dict(variant=cfg + ('' if ref is None else '/' + ref), N=len(sw2['intervals']), same_pid=bool((L['pid'] == L2['pid']).all()),
                        max_share_diff=dmax, max_share_diff_rel_change=drel, max_share_diff_rel_level=dlev,
                        uncertified_base=sum(1 for b in sw['breakpoints'] if b.relevant and b.tier is None),
                        uncertified_variant=sum(1 for b in sw2['breakpoints'] if b.relevant and b.tier is None)))
    out['records'].append(dict(pair=p, N=len(sw['intervals']), variants=res, time=time.perf_counter() - t0))
    print(p, res, flush=True)
    json.dump(clean(out), open(a.out, 'w'))
