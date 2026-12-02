"""F3: NETGEN problems (Klingman, Napier and Stutz 1974) regenerated with the distributed C generator (DIMACS archive), built
locally from the archive sources (changes, marked in the local copy: the function random() renamed ng_random() to compile with a
modern C library, and MAXARCS raised from 40000 to 100000 for Netlib problems 108-110).  Node-arc LP in standard form: node balances, capacity rows x_a + sigma_a = u_a on capacitated arcs
(arcs whose bound is at least the total supply are uncapacitated)."""
import os as _os
_ROOT = _os.environ.get('PATHLEDGER_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import subprocess, numpy as np, scipy.sparse as sp, os
from pathledger.hlp import ParamLP
from pathledger.ledger import Hierarchy

NETGEN_BIN = _os.path.join(_ROOT, 'build', 'netgen', 'netgen')
PROBLEMS = _os.path.join(_ROOT, 'data', 'dimacs-netgen', 'problems.40')
NETLIB = _os.path.join(_ROOT, 'data', 'netlib-netgen', 'netgen')


def problems40():
    toks = open(PROBLEMS).read().split()
    out = {}; i = 0
    while i < len(toks):
        seed = int(toks[i]); prob = int(toks[i + 1]); parms = [int(x) for x in toks[i + 2:i + 15]]
        out[prob] = (seed, parms); i += 15
    return out


def netlib_data0():
    """problems 101-150 of the Netlib archive (fixed-width Fortran records) and the published optimal values."""
    txt = open(NETLIB).read()
    d0 = txt.split("sed >data0 <<'//GO.SYSIN DD data0' 's/^-//'")[1].split('//GO.SYSIN DD data0')[0]
    lines = [l[1:] if l.startswith('-') else l for l in d0.splitlines()]
    probs = {}
    for a, l in enumerate(lines):
        p = l.split()
        if len(p) == 2 and p[0].isdigit() and len(p[0]) == 8 and p[1].isdigit() and 101 <= int(p[1]) <= 150:
            r = lines[a + 1]
            cut = [(0, 5), (5, 10), (10, 15), (15, 20), (20, 25), (25, 30), (30, 40), (40, 45), (45, 50), (50, 55), (55, 60), (60, 70), (70, 80)]
            vals = [int(r[s:e]) if r[s:e].strip() else 0 for s, e in cut]
            probs[int(p[1])] = (int(p[0]), vals)
    opt = {}
    for l in txt.splitlines():
        l2 = l[1:] if l.startswith('-') else l
        q = l2.split()
        if len(q) == 2 and q[0].isdigit() and 101 <= int(q[0]) <= 150:
            try: opt[int(q[0])] = float(q[1])
            except ValueError: pass
    return probs, opt


def generate(seed, prob, parms):
    inp = '%d\n%d %s\n' % (seed, prob, ' '.join(str(x) for x in parms))
    out = subprocess.run([NETGEN_BIN], input=inp, capture_output=True, text=True, timeout=600).stdout
    nodes = 0; sup = {}; arcs = []; asn = False
    for l in out.splitlines():
        if l.startswith('p '):
            p = l.split(); asn = p[1] == 'asn'; nodes = int(p[2])
        elif l.startswith('n '):
            p = l.split(); sup[int(p[1])] = int(p[2]) if len(p) > 2 else 1        # assignment format: source nodes only
        elif l.startswith('a '):
            p = l.split()
            if len(p) == 4: arcs.append((int(p[1]), int(p[2]), 0, -1, int(p[3])))   # assignment arc: u v cost
            else: arcs.append((int(p[1]), int(p[2]), int(p[3]), int(p[4]), int(p[5])))
    if not arcs: raise RuntimeError('generator produced no arcs: ' + out.strip().splitlines()[0] if out.strip() else 'no output')
    a = np.array(arcs, dtype=np.int64)
    if a[:, :2].min() < 1 or a[:, :2].max() > nodes:
        raise RuntimeError('generator produced arcs with node ids outside 1..%d (%d arcs)' % (nodes, int(((a[:, :2] < 1) | (a[:, :2] > nodes)).any(1).sum())))
    s = np.zeros(nodes)
    for i, v in sup.items(): s[i - 1] = v
    if asn:
        s[s == 0] = -1.0                                                   # every non-source node is a sink with demand 1
        a[a[:, 3] < 0, 3] = int(s[s > 0].sum())                            # uncapacitated
    return dict(nodes=nodes, supply=s, tail=a[:, 0] - 1, head=a[:, 1] - 1, low=a[:, 2], cap=a[:, 3].astype(float), cost=a[:, 4].astype(float), text=out)


def solve_value(net, sink_slack=False):
    """optimal value with HiGHS (bounds native): equality balances, or the Netlib AMPL reading (sources may ship less, sinks may
    absorb more)."""
    import highspy
    nN = net['nodes']; m = len(net['tail'])
    A = sp.csr_matrix((np.r_[np.ones(m), -np.ones(m)], (np.r_[net['tail'], net['head']], np.r_[np.arange(m), np.arange(m)])), shape=(nN, m))
    s = net['supply']
    if sink_slack:
        lo = np.where(s > 0, 0.0, s); hi = np.where(s > 0, s, np.where(s < 0, s, 0.0))
        # net_out = supply: sources 0 <= out <= supply; sinks: net_out <= -demand (absorb at least demand)
        lo = np.where(s > 0, 0.0, np.where(s < 0, -highspy.kHighsInf, 0.0)); hi = np.where(s > 0, s, np.where(s < 0, s, 0.0))
    else:
        lo = s; hi = s
    from pathledger.hlp import build_highs, run
    h = build_highs(net['cost'], np.zeros(m), net['cap'], A.tocsc(), lo, hi, 'dual', 'on')
    st = run(h, 'verify')
    return h.getInfo().objective_function_value if st == highspy.HighsModelStatus.kOptimal else None


def build_lp(net, k_cost=2, seed=0, name='netgen'):
    """standard-form LP with drivers: volume (all supplies and demands), supply shift (two halves of the sources, balanced),
    cost multipliers on k_cost groups of arcs by cost quantile (default 2: lowest and highest third), capacity derate on
    capacitated arcs (if any), else demand shift between two halves of the sinks."""
    nN = net['nodes']; m = len(net['tail']); s = net['supply']; tot = s[s > 0].sum()
    capd = net['cap'] < tot                                     # capacitated arcs
    ci = np.nonzero(capd)[0]; nc = len(ci)
    Ainc = sp.csr_matrix((np.r_[np.ones(m), -np.ones(m)], (np.r_[net['tail'], net['head']], np.r_[np.arange(m), np.arange(m)])), shape=(nN, m))
    top = sp.hstack([Ainc, sp.csr_matrix((nN, nc))])
    bot = sp.hstack([sp.csr_matrix((np.ones(nc), (np.arange(nc), ci)), shape=(nc, m)), sp.identity(nc)])
    # the node balances sum to zero: the last one is dropped so that A has full row rank
    keep_rows = np.r_[np.arange(nN - 1), nN + np.arange(nc)]
    A = sp.vstack([top, bot]).tocsr()[keep_rows]; n = m + nc; r = nN - 1 + nc
    b0 = np.concatenate([s, net['cap'][ci]])[keep_rows]
    drivers = ['volume', 'supply_shift']
    src = np.nonzero(s > 0)[0]; snk = np.nonzero(s < 0)[0]
    Bcols = []
    Bcols.append(np.concatenate([s, np.zeros(nc)]))
    hA = src[: len(src) // 2]; hB = src[len(src) // 2:]
    v = np.zeros(nN + nc)
    if len(hA) and len(hB):
        v[hA] = s[hA]; v[hB] = -s[hB] * s[hA].sum() / s[hB].sum()
    Bcols.append(v)
    Ccols = [np.zeros(n), np.zeros(n)]
    qs = np.quantile(net['cost'], np.linspace(0, 1, 3 * k_cost // 2 + 2)) if False else None
    # cost groups: k_cost groups by cost quantile; with k_cost = 2: lowest third and highest third
    if k_cost == 2:
        q1, q2 = np.quantile(net['cost'], [1 / 3, 2 / 3]); groups = [net['cost'] <= q1, net['cost'] > q2]
    else:
        edges = np.quantile(net['cost'], np.linspace(0, 1, k_cost + 1)); lab = np.clip(np.searchsorted(edges, net['cost'], side='right') - 1, 0, k_cost - 1)
        groups = [lab == g for g in range(k_cost)]
    for gmask in groups:
        cc = np.zeros(n); cc[:m] = np.where(gmask, net['cost'], 0.0); Ccols.append(cc); Bcols.append(np.zeros(nN + nc)); drivers.append('cost_g%d' % len(drivers))
    Bcols_full = Bcols; Ccols_full = Ccols
    if nc:
        v = np.zeros(nN + nc); v[nN:] = -net['cap'][ci]; Bcols_full.append(v); Ccols_full.append(np.zeros(n)); drivers.append('derate')
    else:
        dA = snk[: len(snk) // 2]; dB = snk[len(snk) // 2:]; v = np.zeros(nN + nc)
        if len(dA) and len(dB): v[dA] = s[dA]; v[dB] = -s[dB] * s[dA].sum() / s[dB].sum()
        Bcols_full.append(v); Ccols_full.append(np.zeros(n)); drivers.append('demand_shift')
    B = np.column_stack(Bcols_full)[keep_rows]; C = np.column_stack(Ccols_full)
    c0 = np.concatenate([net['cost'], np.zeros(nc)])
    lp = ParamLP(A, b0, B, c0, C, name=name)
    lp.meta = dict(nodes=nN, arcs=m, cap_idx=ci, drivers=drivers, tail=net['tail'], head=net['head'], supply=s, capd=capd)
    return lp


def ranges_for(drivers):
    R = []
    for d in drivers:
        if d == 'volume': R.append((-0.10, 0.10))
        elif d in ('supply_shift', 'demand_shift'): R.append((-0.10, 0.10))
        elif d == 'derate': R.append((0.0, 0.2))
        else: R.append((-0.3, 0.5))
    return R


def indicators(lp, x0, x1, n_arcs=200, seed=0):
    """hierarchy: system (total flow), technology level = outflow of each source node, arc level = sampled arcs (all arcs
    positive at an end, capped at n_arcs by a seeded sample), parent of an arc = its tail source node if it leaves a source,
    else the system."""
    m = lp.meta; arcs = m['arcs']; n = lp.n; s = m['supply']
    src = np.nonzero(s > 0)[0]
    pos = np.nonzero((x0[:arcs] > 1e-9) | (x1[:arcs] > 1e-9))[0]
    rng = np.random.default_rng(seed)
    if len(pos) > n_arcs: pos = np.sort(rng.choice(pos, n_arcs, replace=False))
    names, levels, parent, cols = [], [], [], []
    w = np.zeros(n); w[:arcs] = 1; names.append('total_flow'); levels.append('system'); parent.append(-1); cols.append(w)
    sidx = {}
    for i in src:
        w = np.zeros(n); w[:arcs] = (m['tail'] == i); sidx[i] = len(names)
        names.append('out%d' % i); levels.append('technology'); parent.append(0); cols.append(w)
    for a in pos:
        w = np.zeros(n); w[a] = 1; names.append('a%d' % a); levels.append('unit'); parent.append(sidx.get(int(m['tail'][a]), 0)); cols.append(w)
    return np.column_stack(cols), Hierarchy(names, levels, parent)


def bridge_ident(lp, P, arc_ids):
    """Graph rule for network models: flow on arc a is identifiable iff a not in P, or a capacitated with sigma_a not in P,
    or a is a bridge of the free graph (edges: arcs in P that are uncapacitated or have sigma in P)."""
    import networkx as nx
    m = lp.meta; arcs = m['arcs']; ci = m['cap_idx']
    sig = np.zeros(arcs, bool); sig_in = np.ones(arcs, bool)
    pos_of = {a: q for q, a in enumerate(ci)}
    free_edge = np.zeros(arcs, bool)
    for a in range(arcs):
        if not P[a]: continue
        if a in pos_of: free_edge[a] = P[arcs + pos_of[a]]
        else: free_edge[a] = True
    Gr = nx.MultiGraph()
    Gr.add_nodes_from(range(m['nodes']))
    for a in np.nonzero(free_edge)[0]: Gr.add_edge(int(m['tail'][a]), int(m['head'][a]), key=int(a))
    # bridges of a multigraph: parallel edges are never bridges
    simple = nx.Graph(); cnt = {}
    for u, v, kk in Gr.edges(keys=True):
        e = (min(u, v), max(u, v)); cnt[e] = cnt.get(e, 0) + 1; simple.add_edge(*e)
    br = set(e for e in nx.bridges(simple) if cnt[(min(e), max(e))] == 1)
    br = set((min(e), max(e)) for e in br)
    out = []
    for a in arc_ids:
        if not P[a]: out.append(True); continue
        if a in pos_of and not P[arcs + pos_of[a]]: out.append(True); continue
        e = (min(int(m['tail'][a]), int(m['head'][a])), max(int(m['tail'][a]), int(m['head'][a])))
        out.append(e in br)
    return np.array(out)
