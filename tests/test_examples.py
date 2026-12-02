"""Unit tests against the worked examples (ledger at a glance, path versus cube, refined-grid divergence,
certificate check)."""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from pathledger import path_sweep, ledger, lp_counter
from pathledger.hlp import Solver
from pathledger.comparators import cube_eval, cube_shares, refined_exact, refined_mc, penalty_cube
from instances.we import we1, dispatch

def close(a, b, tol=0.06): return np.allclose(np.asarray(a, float), np.asarray(b, float), atol=tol)

def test_we1_ledger():
    lp, th0, th1, G, names = we1()
    sw = path_sweep(lp, th0, th1, G)
    assert sw['status'] == 'ok'
    assert len(sw['breakpoints']) == 1 and abs(sw['breakpoints'][0].t - 1/3) < 1e-7
    b = sw['breakpoints'][0]
    assert b.tier == 2, (b.tier, b.reason)                 # tier 1 fails: G1 tied after t_b
    assert b.tier2_lps == 4 * 3 - 2, b.tier2_lps          # 4k-2 closure-membership LPs at the first step eps0 (plus the breakpoint LP)
    assert close(b.push / np.linalg.norm(b.push), np.array([50, -27.5, 0]) / np.linalg.norm([50, -27.5, 0]), 1e-6)
    assert abs(b.lam - 31 / 9) < 1e-6
    assert abs(b.kink - (-1575)) < 1e-3 or abs(abs(b.kink) - 1575) < 1e-3
    L = ledger(sw, G)
    assert list(L['pid']) == [False, False, True, True]
    gas = L['items'][2]; coal = L['items'][3]
    assert close(gas['shares'], [-155.56, 85.56, 20]) and abs(gas['total'] + 50) < 1e-6 and not gas['joint']
    assert close(coal['shares'], [155.56, -85.56, 10]) and abs(coal['total'] - 80) < 1e-6
    assert abs(gas['exact_err']) < 1e-6 and abs(coal['exact_err']) < 1e-6
    return sw, L

def test_dispatch_cube():
    lp, th0, th1, G, names = dispatch(100.0)
    sw = path_sweep(lp, th0, th1, G); L = ledger(sw, G)
    assert L['pid'][0] and close(L['items'][0]['shares'], [0, 0])                 # G1 runs at 50 on the whole path
    # cube shares of G1 under the three plans the solver may return at the tied hybrid (d0, w1): 30, 40, 50
    for x, exp in ((30, (10, -10)), (40, (5, -5)), (50, (0, 0))):
        v = np.array([50, 50, x, 50.])   # masks: {} , {d}, {w}, {d,w}; G1 at n=140,180 -> 50 ; at n=80 -> x ; n=120 -> 50
        from pathledger.comparators import shapley_full
        assert close(shapley_full(v, 2), exp, 1e-9)
    lp, th0, th1, G, names = dispatch(70.0)
    sw = path_sweep(lp, th0, th1, G); L = ledger(sw, G)
    assert close(L['items'][1]['shares'], [4000, -6000], 1e-6)
    idx, V, cost = cube_eval(Solver(lp, 'dual'), th0, th1, G, th1 != th0)
    assert np.isnan(V[1]).all()                                                     # (d1, w0) infeasible
    sh, frac = cube_shares(V, 2)
    assert close(sh[:, 1], [3000, -5000], 1e-6) and abs(frac - 0.5) < 1e-12
    pen = penalty_cube(lp, th0, th1, G, th1 != th0, [1e3, 1e4])
    s3, s4 = np.array(pen[0]['cost_shares']), np.array(pen[1]['cost_shares'])
    assert close((s4 - s3) / 9e3, [5, -5], 1e-6)                                    # slopes (5,-5) in M
    assert close(s3 - 1e3 * np.array([5, -5]), [3000, -5000], 1e-4)
    return True

def test_divergence_numbers():
    TH0 = np.array([15., 25., 120.]); TH1 = np.array([40., 80., 150.])
    def g1(xi, slabs, h=0.04):
        th = TH0 + xi * (TH1 - TH0); eta = 2 * th[:, 0] - 0.5 * th[:, 1] - 25; d = th[:, 2]
        fmin = np.where(eta < 0, 50., 0.); fmax = np.where(eta < 0, 50., np.minimum(50., d - 100))
        inW = np.zeros(len(d), bool)
        for t in slabs: inW |= (xi[:, 0] >= t) & (xi[:, 1] < t + h) & (xi[:, 0] < t + h + 0.05)
        return np.where(inW & (eta > 0), fmax, fmin)
    for sl, exp in (([], -104.8), ([0.5], -91.1), ([0.45, 0.7], -73.5), ([0.42, 0.62, 0.82], -59.0)):
        v = refined_exact(lambda x: g1(x, sl), 3, 60)[0]
        assert abs(v - exp) < 0.05, (sl, v)
    return True

def test_refined_mc_identifiable():
    """MC refined grid with an LP selection on the gas total (path-identifiable) approaches the ledger."""
    lp, th0, th1, G, names = we1()
    sh, se, npts = refined_mc(Solver(lp, 'dual'), th0, th1, G[:, [2]], th1 != th0, m=30, walks=400, seed=1)
    exact30 = np.array([-137.47, 68.28, 19.19])        # exact lattice sum at m = 30 (refined_exact on the analytic gas total)
    assert (np.abs(sh[:, 0] - exact30) <= 4 * se[:, 0] + 0.5).all(), (sh[:, 0], se[:, 0])
    return sh[:, 0], se[:, 0]

if __name__ == '__main__':
    import json
    res = {}
    sw, L = test_we1_ledger()
    res['we1'] = dict(breakpoint_t=sw['breakpoints'][0].t, tier=sw['breakpoints'][0].tier, tier2_points=sw['breakpoints'][0].tier2_lps,
                      eps=sw['breakpoints'][0].eps, lam=sw['breakpoints'][0].lam, kink=sw['breakpoints'][0].kink,
                      gas=L['items'][2]['shares'].tolist(), coal=L['items'][3]['shares'].tolist(), lp_counts=sw['lp_counts']); print('WE1 ok; breakpoint tier', sw['breakpoints'][0].tier, 'tier2 LPs', sw['breakpoints'][0].tier2_lps,
                                     'eps', sw['breakpoints'][0].eps, 'LPs', sw['lp_counts'])
    print('gas', L['items'][2]['shares'], 'coal', L['items'][3]['shares'])
    print('dispatch', test_dispatch_cube()); print('divergence', test_divergence_numbers())
    mc = test_refined_mc_identifiable(); print('refined MC', mc)
    res['dispatch_cube'] = 'pass'; res['divergence_m60'] = 'pass'; res['refined_mc_gas_m30'] = dict(shares=mc[0].tolist(), se=mc[1].tolist())
    if len(sys.argv) > 1: json.dump(res, open(sys.argv[1], 'w'), indent=1)
