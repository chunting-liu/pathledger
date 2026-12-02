"""Optimal partition at a point (max-support LP), linear algebra of a face (row-space and range tests through an optimal
basis), the 1+2 LP ranging test, region-extent LPs along the path and closure-membership LPs (Tier 2)."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
from .hlp import build_highs, run, OPT, INF, INFEAS, FEAS_TOL

REL_P = 1e-8     # primal positivity threshold relative to ||b||_inf
REL_D = 1e-8     # reduced-cost threshold relative to ||c||_inf


def tolerances(lp, th):
    b = lp.b(th); c = lp.c(th)
    return REL_P * max(1.0, np.abs(b).max(initial=0)), REL_D * max(1.0, np.abs(c).max(initial=0))


MARGIN = 1e2     # a support value within a factor MARGIN of its column threshold is marginal (range-checked)


def column_tolerances(lp, th):
    """per-column support and reduced-cost thresholds, invariant to scaling rows and to unrelated rows:
    tp_j = REL_P max(1, max_i |b_i| / |A_ij|) over the rows of column j, td_j = REL_D max(1, |c_j|)."""
    b = np.abs(lp.b(th)); A = lp.Acsc
    ratio = np.zeros(lp.n)
    for j in range(lp.n):
        lo, hi = A.indptr[j], A.indptr[j + 1]
        v = np.abs(A.data[lo:hi]); nz = v > 0                      # explicit zeros in the sparse matrix are ignored
        if nz.any():
            ratio[j] = (b[A.indices[lo:hi]][nz] / v[nz]).max()
    return REL_P * np.maximum(1.0, ratio), REL_D * np.maximum(1.0, np.abs(lp.c(th)))


class PointFace:
    """Partition (P) at theta, the solver's optimal basic solution there and the number of max-support LPs used."""
    pass


def max_support(lp, th, Zfix, P0, R, tp):
    """Columns of R that are positive in some optimal plan, given that columns Zfix are zero on the optimal face.
    tp is a per-column threshold array.  Also returns the columns whose largest value found is marginal."""
    found_total = np.zeros(lp.n, bool); nlp = 0; marginal = np.zeros(lp.n, bool)
    R = R.copy()
    if not R.any(): return found_total, nlp, marginal
    b = lp.b(th); Ridx = np.nonzero(R)[0]; nR = len(Ridx)
    tpR = tp[Ridx]
    noise = 10 * FEAS_TOL * max(1.0, np.abs(b).max(initial=0))      # values below this are solver noise, never marginal
    cap = np.maximum(1e4 * tpR, 1e-3)
    # columns: x (n) then z (nR); rows: A x = b ; x_R - z >= 0
    ub = np.full(lp.n, INF); ub[Zfix] = 0.0
    lb = lp.lb()
    Ax = sp.hstack([lp.A, sp.csr_matrix((lp.r, nR))])
    Sel = sp.csr_matrix((np.ones(nR), (np.arange(nR), Ridx)), shape=(nR, lp.n))
    Az = sp.hstack([Sel, -sp.identity(nR)])
    M = sp.vstack([Ax, Az]).tocsc()
    cost = np.concatenate([np.zeros(lp.n), -np.ones(nR)])
    h = build_highs(cost, np.concatenate([lb, np.zeros(nR)]), np.concatenate([ub, cap]), M,
                    np.concatenate([b, np.zeros(nR)]), np.concatenate([b, np.full(nR, INF)]), 'dual', 'on')
    active = np.ones(nR, bool)
    while active.any():
        st = run(h, 'maxsupport'); nlp += 1
        if st != OPT: break
        z = np.array(h.getSolution().col_value)[lp.n:]
        newly = active & (z > tpR)
        lowR = np.maximum(tpR / MARGIN, noise)
        marginal[Ridx[active & (z > lowR) & (z <= tpR * MARGIN)]] = True
        if not newly.any(): break
        found_total[Ridx[newly]] = True; active &= ~newly
        h.changeColsCost(int(newly.sum()), (lp.n + np.nonzero(newly)[0]).astype(np.int32), np.zeros(int(newly.sum())))
    return found_total, nlp, marginal


def point_face(lp, th, solver):
    """Partition at theta from the solver's optimal basic solution plus the max-support LP."""
    o = solver.solve(th, basis=True)
    pf = PointFace(); pf.sol = o; pf.th = np.asarray(th, float)
    if o.x is None: pf.P = None; return pf
    tp, td = tolerances(lp, th); pf.tp = tp; pf.td = td
    tpj, tdj = column_tolerances(lp, th); pf.tpj = tpj; pf.tdj = tdj
    Zd = (~lp.free) & (o.rd > tdj)
    P0 = lp.free | (o.x > tpj)
    R = (~Zd) & (~P0)
    found, nlp, marg = max_support(lp, th, Zd, P0, R, tpj)
    # marginal support: basic values or largest face values within a factor MARGIN of the column's support threshold
    # (reduced costs are not used here: their noise under row scaling would flag columns whose support is not in doubt)
    noise = 10 * FEAS_TOL * max(1.0, np.abs(lp.b(th)).max(initial=0))
    marg |= (~lp.free) & (o.x > np.maximum(tpj / MARGIN, noise)) & (o.x <= tpj * MARGIN)
    pf.P = P0 | found; pf.n_maxsupport = nlp; pf.marginal = marg
    return pf


class FaceLA:
    """Linear algebra of the face {A_P x_P = b} through a nonsingular basis M = [A_Bc, I_Br] of the full model.
    Gives: row-space residuals (identifiability), range residuals (regularity), and the derivatives of F = w'b."""
    def __init__(s, lp, P, cb, rb):
        s.lp = lp; s.P = P
        Bc = np.nonzero(cb)[0]; Br = np.nonzero(rb)[0]
        s.Bc = Bc; s.Br = Br
        r = lp.r
        if len(Bc) + len(Br) != r: raise ValueError('basis size %d != %d' % (len(Bc) + len(Br), r))
        M = sp.hstack([lp.Acsc[:, Bc], sp.csc_matrix((np.ones(len(Br)), (Br, np.arange(len(Br)))), shape=(r, len(Br)))]).tocsc()
        s.lu = spla.splu(M, permc_spec='COLAMD')
        pos_inP = np.concatenate([P[Bc], np.zeros(len(Br), bool)])       # basis positions holding a column of P
        s.Qpos = np.nonzero(~pos_inP)[0]; s.BPpos = np.nonzero(pos_inP)[0]
        s.NP = np.nonzero(P & ~cb)[0]
        s.basis_cols = np.concatenate([Bc, -1 - Br])
        nq, nnp = len(s.Qpos), len(s.NP)
        if nq and nnp:
            ANP = lp.Acsc[:, s.NP]
            if nq <= nnp:
                EQ = np.zeros((r, nq)); EQ[s.Qpos, np.arange(nq)] = 1.0
                W = s.lu.solve(EQ, trans='T')                # M^-T E_Q
                s.DQ = np.asarray((ANP.T @ W).T)              # (M^-1 A_NP)[Q,:]
            else:
                Dfull = s.lu.solve(ANP.toarray()); s.DQ = Dfull[s.Qpos]
        else:
            s.DQ = np.zeros((nq, nnp))
        if nq and nnp:
            U, sv, Vt = np.linalg.svd(s.DQ, full_matrices=True)
            rank = int((sv > 1e-10 * max(1.0, sv.max(initial=0))).sum())
            s.K = Vt[rank:].T; s.rank = rank; s.pinv = np.linalg.pinv(s.DQ, rcond=1e-10)
        else:
            s.K = np.eye(nnp); s.rank = 0; s.pinv = np.zeros((nnp, nq))
        s.face_dim = s.K.shape[1]

    def _basis_part(s, G):
        """G (n x q) -> values at basis positions, zero at Q positions."""
        Gb = np.zeros((s.lp.r, G.shape[1]))
        nb = len(s.Bc)
        Gb[:nb] = G[s.Bc]
        Gb[s.Qpos] = 0.0
        return Gb

    def rho(s, G):
        G = np.asarray(G, float).reshape(s.lp.n, -1)
        Y = s.lu.solve(s._basis_part(G), trans='T')
        return G[s.NP] - (s.lp.Acsc[:, s.NP].T @ Y), Y

    def rowspace_residual(s, G, chunk=256):
        """relative residual of g_P in row(A_P) for each column of G: ||K' rho|| / (1 + ||g_P||)."""
        G = np.asarray(G, float).reshape(s.lp.n, -1); q = G.shape[1]; out = np.zeros(q)
        for a in range(0, q, chunk):
            Gc = G[:, a:a + chunk]; rho, _ = s.rho(Gc)
            num = np.linalg.norm(s.K.T @ rho, axis=0) if s.face_dim else np.zeros(Gc.shape[1])
            den = 1.0 + np.linalg.norm(Gc[s.P], axis=0)
            out[a:a + chunk] = num / den
        return out

    def range_residual(s, V):
        """relative residual of each column v of V in range(A_P)."""
        V = np.asarray(V, float).reshape(s.lp.r, -1)
        Z = s.lu.solve(V); zq = Z[s.Qpos]
        if len(s.Qpos) == 0: return np.zeros(V.shape[1]), Z, np.zeros((len(s.NP), V.shape[1]))
        a = s.pinv @ zq
        res = np.linalg.norm(s.DQ @ a - zq, axis=0) / (1.0 + np.linalg.norm(V, axis=0))
        return res, Z, a

    def dF(s, G, V):
        """derivative g_P' u with A_P u = v for each g (columns of G) and v (columns of V): returns (q x kv)."""
        G = np.asarray(G, float).reshape(s.lp.n, -1); V = np.asarray(V, float).reshape(s.lp.r, -1)
        _, Z, a = s.range_residual(V)
        out = np.zeros((G.shape[1], V.shape[1]))
        for c0 in range(0, G.shape[1], 256):
            Gc = G[:, c0:c0 + 256]; Gb = s._basis_part(Gc); rho, _ = s.rho(Gc)
            out[c0:c0 + 256] = Gb.T @ Z + (rho.T @ a if len(s.NP) else 0.0)
        return out


def _parts(lp, P, th0, D, config='dual'):
    """two LPs in t: primal part [x_P, t]: A_P x_P - (B D) t = b(th0), x_P >= 0; dual part [y, t]: A_P' y - (C_P D) t = c_P(th0),
    A_Z' y - (C_Z D) t <= c_Z(th0).  The closure of the region of P meets the path where both are feasible."""
    Pi = np.nonzero(P)[0]; Zi = np.nonzero(~P)[0]
    BD = lp.B @ D; CD = lp.C @ D; nP = len(Pi); r = lp.r
    b = lp.b(th0); c = lp.c(th0)
    Mp = sp.hstack([lp.Acsc[:, Pi], sp.csc_matrix(-BD.reshape(-1, 1))]).tocsc()
    hp = build_highs(np.zeros(nP + 1), np.r_[np.where(lp.free[Pi], -INF, 0.0), 0.0], np.r_[np.full(nP, INF), 1.0], Mp, b, b, config, 'on')
    AT = lp.AT
    Md = sp.vstack([sp.hstack([AT[Pi], sp.csr_matrix(-CD[Pi].reshape(-1, 1))]), sp.hstack([AT[Zi], sp.csr_matrix(-CD[Zi].reshape(-1, 1))])]).tocsc()
    hd = build_highs(np.zeros(r + 1), np.r_[np.full(r, -INF), 0.0], np.r_[np.full(r, INF), 1.0], Md,
                     np.r_[c[Pi], np.full(len(Zi), -INF)], np.r_[c[Pi], c[Zi]], config, 'on')
    return hp, hd, Pi, nP


def _opt_t(h, ncol, sense, kind):
    cost = np.zeros(ncol); cost[-1] = -1.0 if sense == 'max' else 1.0
    h.changeColsCost(ncol, np.arange(ncol, dtype=np.int32), cost)
    st = run(h, kind)
    if st != OPT: return None, None
    v = np.array(h.getSolution().col_value); return float(v[-1]), v


def _at_t(h, ncol, t, kind):
    h.changeColsCost(ncol, np.arange(ncol, dtype=np.int32), np.zeros(ncol))
    h.changeColBounds(ncol - 1, t, t)
    st = run(h, kind)
    h.changeColBounds(ncol - 1, 0.0, 1.0)
    if st != OPT: return None
    return np.array(h.getSolution().col_value)


def extent(lp, P, th0, D, which):
    """'max' or 'min' t in [0,1] such that theta(t) lies in the closure of the region of partition P.
    Returns t, x (full, zero off P), y at that t; None if the closure misses the path."""
    hp, hd, Pi, nP = _parts(lp, P, th0, D)
    tpv, vp = _opt_t(hp, nP + 1, which, 'extent')
    if tpv is None: return None
    tdv, vd = _opt_t(hd, lp.r + 1, which, 'extent')
    if tdv is None: return None
    t = min(tpv, tdv) if which == 'max' else max(tpv, tdv)
    if which == 'max' and tdv < tpv - 1e-12 or which == 'min' and tdv > tpv + 1e-12:
        vp = _at_t(hp, nP + 1, t, 'extent')
        if vp is None: return None
    elif tpv != t:
        vd = _at_t(hd, lp.r + 1, t, 'extent')
        if vd is None: return None
    x = np.zeros(lp.n); x[Pi] = vp[:nP]; y = vd[:lp.r]
    return t, x, y


def closure_member(lp, P, th):
    """closure-membership program (primal part, then dual part): is theta in the closure of the region of partition P?"""
    hp, hd, Pi, nP = _parts(lp, P, np.asarray(th, float), np.zeros(lp.k))
    hp.changeColBounds(nP, 0.0, 0.0); hd.changeColBounds(lp.r, 0.0, 0.0)
    if run(hp, 'tier2') != OPT: return False
    return run(hd, 'tier2') == OPT


def face_range(lp, th, G, vstar=None, rel=0.0, config='dual'):
    """1+2 LP ranging test: min and max of g'x over {Ax=b, x>=0, c'x <= v* + rel(1+|v*|)}; the objective row is first
    imposed with no slack (rel = 0) and relaxed to 1e-12, then 1e-10, only if HiGHS reports that LP infeasible.
    Returns (lo, hi) arrays."""
    G = np.asarray(G, float).reshape(lp.n, -1)
    b = lp.b(th); c = lp.c(th)
    if vstar is None:
        from .hlp import Solver
        o = Solver(lp, 'dual').solve(th)
        if o.x is None: return None
        vstar = o.obj
    M = sp.vstack([lp.A, sp.csr_matrix(c.reshape(1, -1))]).tocsc()
    idx = np.arange(lp.n, dtype=np.int32)
    lo = np.zeros(G.shape[1]); hi = np.zeros(G.shape[1])
    for q in range(G.shape[1]):
        for sgn, arr in ((1, lo), (-1, hi)):
            for rr in (rel, 1e-12, 1e-10):
                h = build_highs(sgn * G[:, q], lp.lb(), np.full(lp.n, INF), M, np.concatenate([b, [-INF]]),
                                np.concatenate([b, [vstar + rr * (1.0 + abs(vstar))]]), config, 'on')
                st = run(h, 'ranging')
                if st == OPT: break
            arr[q] = sgn * h.getInfo().objective_function_value if st == OPT else -sgn * np.inf
    return lo, hi


def face_argopt(lp, th, g, P, sense):
    """extreme selection: optimal plan minimising (sense=1) or maximising (sense=-1) g'x over the optimal face
    {A x = b, x >= 0, x_Z = 0} given by the optimal partition P at theta."""
    b = lp.b(th)
    ub = np.full(lp.n, INF); ub[~P] = 0.0
    h = build_highs(sense * np.asarray(g, float), lp.lb(), ub, lp.Acsc, b, b, 'dual', 'on')
    st = run(h, 'extreme_sel')
    if st != OPT: return None
    return np.array(h.getSolution().col_value)
