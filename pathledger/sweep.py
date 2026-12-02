"""Path sweep: intervals of constant optimal partition along theta(t) = theta0 + t*D, their regularity and
identifiability (row-space test), breakpoints with the value kink, Tier 1 (pivot) and Tier 2 (closure-membership) certification."""
import numpy as np, time, scipy.sparse.linalg as spla
from .hlp import Solver, lp_counter
from .face import point_face, FaceLA, extent, closure_member, tolerances, face_range


class Interval: pass
class Breakpoint: pass


def _grad_value(lp, x, y):
    """theta-gradient of the optimal value of a region at a closure point: C' x + B' y (envelope)."""
    return lp.C.T @ x + lp.B.T @ y


def _basis_state(lp, Bc, th):
    """basic values of the column basis Bc and reduced costs of all columns at theta (exact linear algebra, no solve)."""
    lu = spla.splu(lp.Acsc[:, Bc].tocsc())
    xB = lu.solve(lp.b(th))
    c = lp.c(th); y = lu.solve(c[Bc], trans='T')
    rd = c - lp.Acsc.T @ y
    return lu, xB, rd


POS_FAC = 1e5     # a margin is clearly positive if it exceeds 1e5 times its tolerance


def tier1(lp, L, R, thb, D, mv):
    """Tableau certificate: adjacent bases differ by one pivot and every strict-margin condition holds at
    the breakpoint itself.  Both bases are evaluated at theta_b; a cost pivot requires all basic values of both bases to
    be strictly positive and r_e (resp. r_l) to be the only vanishing nonbasic reduced cost of beta- (resp. beta+); a
    right-hand-side pivot requires x_l to be the only vanishing basic value of beta- and all nonbasic reduced costs of
    both bases to be strictly positive.  Values between the vanishing and the positive threshold, which a tie at the
    margin or poor conditioning produces, are routed to Tier 2.  Returns (pushes d, reason)."""
    oL, oR = L.sol, R.sol
    if oL.cb is None or oR.cb is None: return None, 'no_basis'
    if oL.rb.any() or oR.rb.any(): return None, 'logical_basic'
    sL = set(np.nonzero(oL.cb)[0]); sR = set(np.nonzero(oR.cb)[0])
    ent = sR - sL; lea = sL - sR
    if len(ent) != 1 or len(lea) != 1: return None, 'multi_pivot' if len(ent) > 1 else 'same_basis'
    for o, pf in ((oL, L), (oR, R)):        # nondegenerate on the open intervals next to t_b
        bc = o.cb
        if (o.x[bc & ~lp.free] <= pf.tp).any() or (o.rd[~bc & ~lp.free] <= pf.td).any(): return None, 'degenerate'
    e = ent.pop(); l = lea.pop()
    if lp.free[e] or lp.free[l]: return None, 'free_pivot'
    tp, td = tolerances(lp, thb)
    BcL = np.nonzero(oL.cb)[0]; BcR = np.nonzero(oR.cb)[0]
    try:
        luL, xL, rdL = _basis_state(lp, BcL, thb)
        luR, xR, rdR = _basis_state(lp, BcR, thb)
    except RuntimeError:
        return None, 'singular'
    # Every margin except the designated one (r_e for a cost pivot, x_l for a right-hand-side pivot) must be clearly
    # positive at t_b: above POS_FAC times its tolerance.  The designated margin vanishes at the exact breakpoint, which
    # the sweep locates only up to a tolerance, so it is required only not to be clearly positive.
    posL = int(np.nonzero(BcL == l)[0][0])
    nbL = ~oL.cb & ~lp.free; nbR = ~oR.cb & ~lp.free
    bfL = ~lp.free[BcL]; bfR = ~lp.free[BcR]
    clear = lambda v, tol: v > POS_FAC * tol
    rdL_ok = clear(rdL, td) | ~nbL; rdR_ok = clear(rdR, td) | ~nbR
    xL_ok = clear(xL, tp) | ~bfL; xR_ok = clear(xR, tp) | ~bfR
    notpos_rc_L = set(np.nonzero(~rdL_ok)[0]); notpos_rc_R = set(np.nonzero(~rdR_ok)[0])
    notpos_x_L = set(BcL[~xL_ok]); notpos_x_R = set(BcR[~xR_ok])
    cost_type = notpos_rc_L == {e} and notpos_rc_R <= {l} and not notpos_x_L and not notpos_x_R
    rhs_type = notpos_x_L == {l} and not notpos_rc_L and not notpos_rc_R
    if cost_type and rhs_type: return None, 'simultaneous'
    if not (cost_type or rhs_type):
        if len(notpos_rc_L) > 1 or len(notpos_rc_R - {l}) > 0: return None, 'tie_reduced_cost'
        if len(notpos_x_L) > 1 or (notpos_x_R - {e}): return None, 'tie_basic_value'
        if notpos_rc_L and notpos_x_L: return None, 'simultaneous'
        return None, 'no_zero'
    if cost_type:   # eta = -r_e
        Ae = lp.Acsc[:, e].toarray().ravel()
        dre = lp.C[e] - Ae @ luL.solve(lp.C[BcL], trans='T')
        d = -dre * D
    else:           # eta = -x_l
        dxl = luL.solve(lp.B)[posL]
        d = -dxl * D
    d = np.where(mv, d, 0.0)
    if d.sum() <= 0: return None, 'push_sign'
    return d, 'cost' if cost_type else 'rhs'


def tier1_legacy(lp, L, R, thb, D, mv):
    """Single-margin tableau test (kept only to count how many of its certificates the full margin
    check keeps): checks the designated entering reduced cost and leaving basic value at t_b, not the other margins."""
    oL, oR = L.sol, R.sol
    if oL.cb is None or oR.cb is None: return None
    if oL.rb.any() or oR.rb.any(): return None
    sL = set(np.nonzero(oL.cb)[0]); sR = set(np.nonzero(oR.cb)[0])
    ent = sR - sL; lea = sL - sR
    if len(ent) != 1 or len(lea) != 1: return None
    for o, pf in ((oL, L), (oR, R)):
        bc = o.cb
        if (o.x[bc & ~lp.free] <= pf.tp).any() or (o.rd[~bc & ~lp.free] <= pf.td).any(): return None
    e = ent.pop(); l = lea.pop()
    BcL = np.nonzero(oL.cb)[0]
    lu = spla.splu(lp.Acsc[:, BcL].tocsc())
    pos = int(np.nonzero(BcL == l)[0][0])
    Ae = lp.Acsc[:, e].toarray().ravel()
    re_b = lp.c(thb)[e] - Ae @ lu.solve(lp.c(thb)[BcL], trans='T')
    xl_b = lu.solve(lp.b(thb))[pos]
    tp, td = tolerances(lp, thb)
    zc, zr = abs(re_b) <= 1e3 * td, abs(xl_b) <= 1e3 * tp
    if zc == zr: return None
    d = (-(lp.C[e] - Ae @ lu.solve(lp.C[BcL], trans='T')) if zc else -lu.solve(lp.B)[pos]) * D
    d = np.where(mv, d, 0.0)
    return d if d.sum() > 0 else None


def tier2(lp, PL, PR, thb, D, n, mv, eps_seq):
    """Closure-membership certificate: 2k-1 points theta_b + eps (v o D), v in {-n, +-e_l}, in cl R_left and 2k-1 with +n in cl R_right."""
    idx = np.nonzero(mv)[0]; k = len(idx)
    nn = n[idx] / np.linalg.norm(n[idx])
    Qm, _ = np.linalg.qr(np.column_stack([nn, np.eye(k)]))
    E = Qm[:, 1:k] if k > 1 else np.zeros((k, 0))          # orthonormal basis of n-perp
    side = [-nn] + [s * E[:, l] for l in range(E.shape[1]) for s in (1, -1)]
    sideR = [nn] + side[1:]
    nlp = 0
    for eps in eps_seq:
        ok = True
        for Pset, vs in ((PL, side), (PR, sideR)):
            for v in vs:
                full = np.zeros(lp.k); full[idx] = v
                th = thb + eps * full * D
                nlp += 1
                if not closure_member(lp, Pset, th): ok = False; break
            if not ok: break
        if ok: return True, eps, nlp
    return False, None, nlp


def _range_check(lp, pf, G, ident, rng_tol):
    """Numerical certificate of the row-space decision: where the face has a marginal column (support value or reduced
    cost within a factor of its threshold), indicators declared identifiable are re-checked by the 1+2 ranging LPs of
    flux variability analysis.  Returns the mask of indicators whose decision is uncertified (range above rng_tol of
    the indicator's scale).  Uncertified indicators are withheld like non-identifiable ones and counted separately."""
    q = G.shape[1]; unc = np.zeros(q, bool)
    marg = getattr(pf, 'marginal', None)
    if marg is None or not marg.any() or not ident.any(): return unc
    idx = np.nonzero(ident)[0]
    fr = face_range(lp, pf.th, G[:, idx])
    if fr is None: unc[idx] = True; return unc
    lo, hi = fr; scale = np.maximum(1.0, np.maximum(np.abs(lo), np.abs(hi)))
    unc[idx] = ~np.isfinite(hi - lo) | ((hi - lo) > rng_tol * scale)
    return unc


def path_sweep(lp, th0, th1, G, tau=1e-7, h0=1e-4, max_intervals=4000, eps_seq=None, time_limit=3600.0,
               do_tier1=True, do_tier2=True, verbose=False, config='dual', rng_tol=1e-6):
    """Returns dict with ends, intervals, breakpoints, LP counts.  G: n x q indicator weights."""
    T0 = time.perf_counter(); c0 = lp_counter.snapshot()['n']
    th0 = np.asarray(th0, float); th1 = np.asarray(th1, float); D = th1 - th0; mv = D != 0
    G = np.asarray(G, float).reshape(lp.n, -1)
    sol = Solver(lp, config, warm=config in ('dual', 'primal'), kind='sweep')
    out = dict(status='ok', D=D)
    E0 = point_face(lp, th0, sol); E1 = point_face(lp, th1, sol)
    if E0.P is None or E1.P is None:
        out['status'] = 'end_unsolvable'; return out
    ints = []; t = 0.0; tol_t = 1e-10
    while t < 1.0 - 1e-12:
        if time.perf_counter() - T0 > time_limit: out['status'] = 'timeout'; break
        if len(ints) >= max_intervals: out['status'] = 'max_intervals'; break
        h = min(h0, 0.5 * (1.0 - t)) if not ints else min(max(h0, 1e-3 * (ints[-1].t1 - ints[-1].t0)), 0.5 * (1.0 - t))
        for attempt in range(60):
            tp_ = t + h
            pf = point_face(lp, th0 + tp_ * D, sol)
            if pf.P is None: out['status'] = 'path_unsolvable'; break
            lo = extent(lp, pf.P, th0, D, 'min')
            if lo is None: h *= 0.5; continue
            if lo[0] > t + tol_t:
                h = 0.5 * (lo[0] - t); continue
            break
        else:
            out['status'] = 'probe_fail'; break
        if out['status'] != 'ok': break
        hi = extent(lp, pf.P, th0, D, 'max')
        if hi is None: out['status'] = 'extent_fail'; break
        I = Interval(); I.t0 = max(t, lo[0]) if ints else 0.0; I.t1 = max(hi[0], tp_); I.P = pf.P; I.pf = pf; I.tprobe = tp_
        I.x0, I.y0 = lo[1], lo[2]; I.x1, I.y1 = hi[1], hi[2]
        ints.append(I); t = I.t1
        if verbose and len(ints) % 10 == 0: print('  intervals', len(ints), 't', round(t, 6), round(time.perf_counter() - T0, 1), flush=True)
    out['intervals'] = ints; out['E0'] = E0; out['E1'] = E1
    out['t_sweep'] = time.perf_counter() - T0
    # ---- per interval: regularity and identifiability via the basis of the probe solve
    q = G.shape[1]
    for I in ints:
        o = I.pf.sol
        try:
            la = FaceLA(lp, I.P, o.cb, o.rb)
        except Exception as ex:
            I.la_error = str(ex); I.regular = False; I.res_id = np.full(q, np.inf); I.uncert = np.zeros(q, bool); I.dF = np.zeros((q, lp.k)); continue
        rB, _, _ = la.range_residual(lp.B[:, mv] * D[mv])
        rC = la.rowspace_residual(lp.C[:, mv])
        I.res_reg = float(max(rB.max(initial=0), rC.max(initial=0)))
        I.regular = I.res_reg <= tau
        I.res_id = la.rowspace_residual(G)
        I.uncert = _range_check(lp, I.pf, G, I.res_id <= tau, rng_tol)
        I.face_dim = la.face_dim
        dF = np.zeros((q, lp.k))
        dF[:, mv] = la.dF(G, lp.B[:, mv])
        I.dF = dF                                         # dF/dtheta_i on the region (valid where identifiable)
        I.g0 = G.T @ I.x0; I.g1 = G.T @ I.x1              # F_j at the two ends of the interval
    for E in (E0, E1):
        la = FaceLA(lp, E.P, E.sol.cb, E.sol.rb); E.res_id = la.rowspace_residual(G); E.face_dim = la.face_dim
        E.uncert = _range_check(lp, E, G, E.res_id <= tau, rng_tol)
        E.g = G.T @ E.sol.x
    # ---- breakpoints
    bps = []
    if eps_seq is None: eps_seq = [1e-2 * 0.5 ** j for j in range(12)]
    for j in range(1, len(ints)):
        L, R = ints[j - 1], ints[j]
        b = Breakpoint(); b.t = 0.5 * (L.t1 + R.t0); b.j = j
        thb = th0 + b.t * D
        gL = _grad_value(lp, L.x1, L.y1); gR = _grad_value(lp, R.x0, R.y0)
        nvec = np.where(mv, (gR - gL) * D, 0.0)
        kink = float(nvec.sum()); b.kink = kink
        scale = max(1.0, np.abs(gL * D).sum(), np.abs(gR * D).sum())
        b.kink_nonzero = abs(kink) > 1e-7 * scale
        b.n = nvec * np.sign(kink) if b.kink_nonzero else None
        b.J = R.g0 - L.g1                                   # jump of F (meaningful for indicators identifiable on both sides)
        b.tier = None; b.reason = None; b.push = None; b.tier2_lps = 0; b.eps = None
        both = (L.res_id <= tau) & (R.res_id <= tau) & ~L.uncert & ~R.uncert
        jscale = np.maximum(1.0, np.maximum(np.abs(L.g1), np.abs(R.g0)))
        b.relevant = bool((both & (np.abs(b.J) > 1e-7 * jscale)).any())      # some node jumps between identifiable pieces
        if not b.relevant: b.reason = 'no_jump'
        dl = tier1_legacy(lp, L.pf, R.pf, thb, D, mv) if b.relevant else None
        b.tier1_legacy = dl is not None; b.push_legacy = None if dl is None else dl / dl.sum()
        if do_tier1 and b.relevant:
            d, why = tier1(lp, L.pf, R.pf, thb, D, mv)
            if d is not None: b.tier = 1; b.push = d; b.reason = why
            else: b.reason = why
        if b.tier is None and b.relevant and do_tier2 and b.kink_nonzero and L.regular and R.regular:
            ok, eps, nlp = tier2(lp, L.P, R.P, thb, D, b.n, mv, eps_seq)
            b.tier2_lps = nlp
            if ok: b.tier = 2; b.push = b.n; b.eps = eps
        if b.push is not None:
            b.lam = float(np.abs(b.push).sum() / abs(b.push.sum()))
            if b.n is not None:
                b.push_vs_kink = float(np.abs(b.push / b.push.sum() - b.n / b.n.sum()).max())
        bps.append(b)
    out['breakpoints'] = bps
    c1 = lp_counter.snapshot()['n']
    out['lp_counts'] = {k_: c1.get(k_, 0) - c0.get(k_, 0) for k_ in set(c1) | set(c0)}
    out['time'] = time.perf_counter() - T0
    return out
