"""F1: PGLib-OPF case -> DC optimal power flow LP in standard form with five affine drivers.
Columns: p'_g = p_g - pmin_g >= 0 (active units), capacity slacks s_g, bus angles theta_i (free, reference bus removed),
branch-limit slacks s+_l, s-_l.  Rows: bus balance, unit capacity p'_g + s_g = pmax-pmin, flow limits +-b_l(th_f-th_t) + s = rate_l.
Linear generator costs (PGLib c2 = 0 in these cases).  No load shedding (infeasible hybrids are possible).
Drivers: 0 system load level (fraction), 1 load shift between the two halves of the bus list (fraction), 2 cost multiplier on
the cheapest third of units, 3 cost multiplier on the most expensive third, 4 rating derate of the five most loaded branches."""
import os as _os
_ROOT = _os.environ.get('PATHLEDGER_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, numpy as np, scipy.sparse as sp
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from read_matpower_m import read_case
from pathledger.hlp import ParamLP, Solver
from pathledger.ledger import Hierarchy

DRIVERS = ['load_level', 'load_shift', 'cost_base', 'cost_peak', 'derate']
PATH = _os.path.join(_ROOT, 'data', 'pglib-opf', 'pglib_opf_case%s.m')


def build(case, rated_branches=None, rate_scale=1.0):
    d = read_case(PATH % case); base = d['baseMVA']
    bus, gen, br, gc = d['bus'], d['gen'], d['branch'], d['gencost']
    nb = len(bus); bid = {int(b): i for i, b in enumerate(bus[:, 0])}
    act = (gen[:, 8] > 0) & (gen[:, 7] > 0)
    gi = np.nonzero(act)[0]; ng = len(gi)
    gbus = np.array([bid[int(gen[g, 0])] for g in gi]); pmax = gen[gi, 8]; pmin = np.maximum(gen[gi, 9], 0.0)
    cost = gc[gi, 5].astype(float)
    br = br[br[:, 10] > 0]; nl = len(br)
    f = np.array([bid[int(x)] for x in br[:, 0]]); t = np.array([bid[int(x)] for x in br[:, 1]])
    ratio = np.where(br[:, 8] == 0, 1.0, br[:, 8]); bl = base / (br[:, 3] * ratio)          # MW per rad
    shift = np.deg2rad(br[:, 9]); Pshift = -bl * shift                                     # MW injected at f, withdrawn at t
    rate = br[:, 5].copy() * rate_scale
    ref = int(np.nonzero(bus[:, 1] == 3)[0][0]); keep = np.array([i for i in range(nb) if i != ref]); na = nb - 1
    colA = {i: q for q, i in enumerate(keep)}
    # incidence (branch x bus) times b
    Bf = sp.csr_matrix((np.concatenate([bl, -bl]), (np.r_[np.arange(nl), np.arange(nl)], np.r_[f, t])), shape=(nl, nb))
    Bf_a = Bf[:, keep]
    Bbus_a = (sp.csr_matrix((np.concatenate([np.ones(nl), -np.ones(nl)]), (np.r_[f, t], np.r_[np.arange(nl), np.arange(nl)])), shape=(nb, nl)) @ Bf_a)
    # columns: p (ng) | s_g (ng) | theta (na) | s+ (nl) | s- (nl)
    n = 2 * ng + na + 2 * nl
    Gm = sp.csr_matrix((np.ones(ng), (gbus, np.arange(ng))), shape=(nb, ng))
    rows_bal = sp.hstack([Gm, sp.csr_matrix((nb, ng)), -Bbus_a, sp.csr_matrix((nb, 2 * nl))])
    rows_cap = sp.hstack([sp.identity(ng), sp.identity(ng), sp.csr_matrix((ng, na + 2 * nl))])
    rows_fp = sp.hstack([sp.csr_matrix((nl, 2 * ng)), Bf_a, sp.identity(nl), sp.csr_matrix((nl, nl))])
    rows_fm = sp.hstack([sp.csr_matrix((nl, 2 * ng)), -Bf_a, sp.csr_matrix((nl, nl)), sp.identity(nl)])
    A = sp.vstack([rows_bal, rows_cap, rows_fp, rows_fm]).tocsr()
    Pd = bus[:, 2] + bus[:, 4]                                  # DC: shunt conductance as load
    inj_shift = np.zeros(nb); np.add.at(inj_shift, f, Pshift); np.add.at(inj_shift, t, -Pshift)
    pmin_bus = np.zeros(nb); np.add.at(pmin_bus, gbus, pmin)
    b0 = np.concatenate([Pd - pmin_bus - inj_shift, pmax - pmin, rate - Pshift, rate + Pshift])
    r = A.shape[0]
    c0 = np.zeros(n); c0[:ng] = cost
    free = np.zeros(n, bool); free[2 * ng:2 * ng + na] = True
    # cost classes: terciles of the unit cost (base, mid, peak)
    q1, q2 = np.quantile(cost, [1 / 3, 2 / 3])
    cls = np.where(cost <= q1, 0, np.where(cost <= q2, 1, 2))
    half = (np.arange(nb) < nb // 2).astype(float)
    B = np.zeros((r, 5)); C = np.zeros((n, 5))
    B[:nb, 0] = Pd
    B[:nb, 1] = Pd * (half - (1 - half))
    C[:ng, 2] = np.where(cls == 0, cost, 0.0); C[:ng, 3] = np.where(cls == 2, cost, 0.0)
    if rated_branches is not None:
        lim = np.zeros(nl); lim[rated_branches] = -rate[rated_branches]
        B[nb + ng:nb + ng + nl, 4] = lim; B[nb + ng + nl:, 4] = lim
    lp = ParamLP(A, b0, B, c0, C, free, name='pglib_' + case)
    lp.meta = dict(case=case, ng=ng, nb=nb, nl=nl, cls=cls, gbus=gbus, half=half, pmax=pmax, pmin=pmin, cost=cost, rate=rate, Bf=Bf_a,
                   ref=ref, keep=keep)
    return lp


def feasible_rate_scale(case):
    """smallest factor in (1, 1.1, 1.25, 1.5, 2) on all branch ratings that makes the published DC case feasible (PGLib ratings are
    set for AC flows; case300_ieee is DC-infeasible at factor 1)."""
    for f_ in (1.0, 1.1, 1.25, 1.5, 2.0):
        if Solver(build(case, rate_scale=f_), 'dual').solve(np.zeros(5)).x is not None: return f_
    return None


def loaded_branches(case, k=5, rate_scale=1.0):
    lp = build(case, rate_scale=rate_scale); m = lp.meta
    o = Solver(lp, 'dual').solve(np.zeros(5))
    th = o.x[2 * m['ng']:2 * m['ng'] + m['nb'] - 1]
    flow = m['Bf'] @ th
    load = np.abs(flow) / np.maximum(m['rate'], 1e-9)
    return np.argsort(-load)[:k], float(o.obj)


def instance(case, seed, ranges=None):
    """Returns lp, th0, th1, G, hierarchy, info.  theta0 = 0 (the case as published); theta1 drawn with the seed; pairs whose
    end theta1 is infeasible are redrawn (count recorded)."""
    rs = feasible_rate_scale(case)
    rb, _ = loaded_branches(case, rate_scale=rs)
    lp = build(case, rated_branches=rb, rate_scale=rs); m = lp.meta
    R = dict(load_level=(-0.05, 0.15), load_shift=(-0.10, 0.10), cost_base=(0.2, 1.0), cost_peak=(-0.3, 0.5), derate=(0.0, 0.3))
    if ranges: R.update(ranges)
    rng = np.random.default_rng(seed); s = Solver(lp, 'dual'); redraw = 0
    th0 = np.zeros(5)
    for _ in range(50):
        th1 = np.array([rng.uniform(*R[d]) for d in DRIVERS])
        if s.solve(th1).x is not None: break
        redraw += 1
    else:
        return None
    ng = m['ng']; n = lp.n
    names = []; levels = []; parent = []; cols = []
    # nodes: system total (0), classes (1..3), regions (4,5), units
    def add(nm, lv, par, w): names.append(nm); levels.append(lv); parent.append(par); cols.append(w)
    w = np.zeros(n); w[:ng] = 1; add('total', 'system', -1, w)
    for c in range(3):
        w = np.zeros(n); w[:ng] = (m['cls'] == c); add('class%d' % c, 'technology', 0, w)
    gh = m['half'][m['gbus']]
    for h in (1, 0):
        w = np.zeros(n); w[:ng] = (gh == h); add('region%d' % (1 - h), 'region', 0, w)
    for u in range(ng):
        w = np.zeros(n); w[u] = 1; add('u%d' % u, 'unit', 1 + int(m['cls'][u]), w)
    G = np.column_stack(cols)
    H = Hierarchy(names, levels, parent)
    return lp, th0, th1, G, H, dict(redraw=redraw, rate_scale=rs, rated_branches=rb.tolist(), th1=th1.tolist())
