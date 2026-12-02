"""Canonical (solver-independent by definition) selections from the optimal face, for the hybrid-cube Shapley value
.  At a scenario theta the optimal face is F(theta) = {x : A x = b(theta), x >= 0, x_j = 0 for j
outside the optimal partition P(theta)}, with P from the max-support LP of face.point_face (relative tolerances 1e-8).
An indicator g is fixed on the face when its row-space residual (FaceLA) is <= tau; its value is then read from the solver's
optimal plan, and only indicators that vary on the face are touched by the rules below.

Rules (each returns the vector G'x of indicator values at theta):
  lex     lexicographic minimum: minimise g_{a1}'x over F, add the row g_{a1}'x <= v1 + eps1, minimise g_{a2}'x, ... over the
          indicators that vary on the face, taken in the fixed order of the indicator list (units in data order, then
          aggregates in hierarchy order); eps = 1e-9 (1 + |v|), relaxed to 1e-8, ..., 1e-4 when a step is not optimal.
          The values are those of the final plan.  If a step still fails the varying indicators get NaN (never the
          solver's plan) and the hybrid is counted in diag['fail'].
  centre  analytic centre of F: argmax sum_{j in P, x_j bounded} log x_j  s.t. A_P x_P = b (free columns carry no barrier
          term and are fixed by the rows).  Damped Newton (infeasible start, scaled to x = 1) from HiGHS interior point
          without crossover on F; stops when the primal residual <= 1e-9 (1 + ||b||_inf) and the Newton decrement^2 <= 1e-12,
          or after 80 iterations (flag recorded).  Not a plan any simplex method returns.
  mid     midpoint of the face range: for every indicator separately (min g'x + max g'x) / 2 over F.  A per-indicator rule,
          not a single plan: an aggregate's value is the midpoint of its own range, not the sum of its units' midpoints.
All three are invariant under the reformulations used in the study (column/row permutation, positive row scaling, redundant
rows) in exact arithmetic: the face, the order of the indicators and the barrier are defined in the original variables."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla, time
from .hlp import build_highs, run, OPT, INF, Solver, lp_counter
from .face import point_face, FaceLA

LEX_EPS = 1e-9
LEX_RELAX = (1e-8, 1e-7, 1e-6, 1e-5, 1e-4)   # successive slacks of the previous level row when a lexicographic step is not optimal


def face_info(lp, th, solver, G, tau):
    pf = point_face(lp, th, solver)
    if pf.P is None: return None
    la = FaceLA(lp, pf.P, pf.sol.cb, pf.sol.rb)
    res = la.rowspace_residual(G)
    return dict(P=pf.P, x=pf.sol.x, vary=res > tau, face_dim=int(la.face_dim))


def _face_highs(lp, th, P):
    b = lp.b(th); ub = np.full(lp.n, INF); ub[~P] = 0.0
    return build_highs(np.zeros(lp.n), lp.lb(), ub, lp.Acsc, b, b, 'dual', 'off')


def lex_values(lp, th, fi, G, order):
    vals = G.T @ fi['x']; cand = [a for a in order if fi['vary'][a]]
    if not cand: return vals, 0, 'ok'
    h = _face_highs(lp, th, fi['P']); idx = np.arange(lp.n, dtype=np.int32); nlp = 0; x = None; last = None; relaxed = 0
    for a in cand:
        g = G[:, a]
        h.changeColsCost(lp.n, idx, g)
        st = run(h, 'canon_lex'); nlp += 1
        if st != OPT:
            h.clearSolver(); st = run(h, 'canon_lex'); nlp += 1
        # a step can end with HiGHS status kUnknown because the previous level row g'x <= v + eps
        # with eps = 1e-9 (1 + |v|) is tighter than the face's attainable primal feasibility (4.7e-7 at four hybrids of
        # case3012wp_k seed 102).  Relax that row's slack step by step instead of abandoning the rule.
        for eps in LEX_RELAX:
            if st == OPT or last is None: break
            r_, vl = last; h.changeRowBounds(r_, -INF, vl + eps * (1.0 + abs(vl))); h.clearSolver()
            st = run(h, 'canon_lex'); nlp += 1; relaxed += 1
        if st != OPT:                       # no fallback to the solver's plan: the rule has no value here
            out = vals.copy(); out[fi['vary']] = np.nan
            return out, nlp, 'fail'
        x = np.array(h.getSolution().col_value); v = float(g @ x)
        nz = np.nonzero(g)[0]
        h.addRow(-INF, v + LEX_EPS * (1.0 + abs(v)), len(nz), nz.astype(np.int32), g[nz]); last = (h.getNumRow() - 1, v)
    return G.T @ x, nlp, ('ok' if not relaxed else 'relaxed')


def mid_values(lp, th, fi, G):
    vals = G.T @ fi['x']; cand = np.nonzero(fi['vary'])[0]
    if not len(cand): return vals, 0, 'ok'
    h = _face_highs(lp, th, fi['P']); idx = np.arange(lp.n, dtype=np.int32); nlp = 0; status = 'ok'
    for a in cand:
        g = G[:, a]; ext = []
        for sgn in (1.0, -1.0):
            h.changeColsCost(lp.n, idx, sgn * g)
            st = run(h, 'canon_mid'); nlp += 1
            if st != OPT:
                h.clearSolver(); st = run(h, 'canon_mid'); nlp += 1
            if st != OPT: status = 'fail'; ext.append(np.nan); continue
            ext.append(float(g @ np.array(h.getSolution().col_value)))
        vals[a] = 0.5 * (ext[0] + ext[1])
    return vals, nlp, status


def analytic_centre(lp, th, P, max_it=80, tol_res=1e-9, tol_dec=1e-12):
    """Returns x (full length, zero off P), info dict."""
    Pi = np.nonzero(P)[0]; A = lp.Acsc[:, Pi].tocsc(); b = lp.b(th); r = lp.r
    free = lp.free[Pi]; bnd = ~free
    # start: HiGHS IPM without crossover on the face (zero objective)
    ub = np.full(lp.n, INF); ub[~P] = 0.0
    h = build_highs(np.zeros(lp.n), lp.lb(), ub, lp.Acsc, b, b, 'ipm_nox', 'off')
    st = run(h, 'canon_ipm')
    x = np.array(h.getSolution().col_value)[Pi] if st == OPT else np.ones(len(Pi))
    xb = x[bnd]; scale_b = max(1.0, np.abs(b).max())
    floor = 1e-6 * max(1e-12, np.abs(xb).max(initial=1.0))
    x[bnd] = np.maximum(xb, floor)
    bnorm = 1.0 + np.abs(b).max(); it = 0; dec2 = np.inf; flag = 'maxit'
    nf = int(free.sum()); delta = 1e-12
    for it in range(1, max_it + 1):
        # scaled variables y_j = x_j / xbar_j on bounded columns (Hessian = I), free columns unscaled (Hessian 0)
        s_ = np.ones(len(Pi)); s_[bnd] = x[bnd]
        As = (A @ sp.diags(s_)).tocsc()
        rp = A @ x - b
        grad = np.zeros(len(Pi)); grad[bnd] = -1.0           # gradient of -sum log y at y = 1
        Hd = np.where(bnd, 1.0, 0.0)
        K = sp.bmat([[sp.diags(Hd + np.where(bnd, 0.0, 1e-14)), As.T], [As, -delta * sp.identity(r)]], format='csc')
        rhs = np.concatenate([-grad, -rp])
        try:
            sol = spla.splu(K, permc_spec='COLAMD').solve(rhs)
        except RuntimeError:
            flag = 'singular'; break
        dy = sol[:len(Pi)]; dx = s_ * dy
        dec2 = float(dy[bnd] @ dy[bnd])
        neg = bnd & (dx < 0)
        amax = min(1.0, 0.99 * float(np.min(-x[neg] / dx[neg]))) if neg.any() else 1.0
        alpha = amax
        feas = np.abs(rp).max() <= tol_res * bnorm
        if feas and dec2 <= tol_dec: flag = 'converged'; break
        # backtracking on the barrier (feasible) or on the residual (infeasible start)
        f0 = -np.log(x[bnd]).sum(); r0 = np.linalg.norm(rp)
        for _ in range(40):
            xn = x + alpha * dx
            if feas:
                if -np.log(xn[bnd]).sum() <= f0 - 0.25 * alpha * dec2: break
            else:
                if np.linalg.norm(A @ xn - b) <= (1 - 0.25 * alpha) * r0 + 1e-15: break
            alpha *= 0.5
        x = x + alpha * dx
    xf = np.zeros(lp.n); xf[Pi] = x
    info = dict(it=it, dec2=dec2, res=float(np.abs(A @ x - b).max() / bnorm), flag=flag, ipm_status=str(st), n_face_cols=len(Pi), n_free=nf,
                min_x=float(x[bnd].min()) if bnd.any() else None)
    return xf, info


def centre_values(lp, th, fi, G):
    if not fi['vary'].any(): return G.T @ fi['x'], dict(flag='fixed', it=0)
    x, info = analytic_centre(lp, th, fi['P'])
    return G.T @ x, info


def canonical_cube(lp, th0, th1, G, order, rules=('lex', 'centre', 'mid'), solver=None, tau=1e-7):
    """Indicator values at all 2^k hybrids (NaN where infeasible) under each canonical rule, using `solver` for the optimal
    plan from which the partition is grown.  Returns dict rule -> V (2^k x q), plus diagnostics."""
    from .comparators import hybrids
    mv = th1 != th0; idx, H = hybrids(th0, th1, mv)
    q = G.shape[1]; out = {r_: np.full((len(H), q), np.nan) for r_ in rules}
    diag = dict(n_infeasible=0, n_vary=[], lps={r_: 0 for r_ in rules}, time={r_: 0.0 for r_ in rules}, fail={r_: 0 for r_ in rules},
                centre=[], face_time=0.0, lex_relaxed=0)
    for m, th in enumerate(H):
        t0 = time.perf_counter(); fi = face_info(lp, th, solver, G, tau); diag['face_time'] += time.perf_counter() - t0
        if fi is None: diag['n_infeasible'] += 1; diag['n_vary'].append(None); continue
        diag['n_vary'].append(int(fi['vary'].sum()))
        for r_ in rules:
            t0 = time.perf_counter()
            if r_ == 'lex':
                v, n_, stt = lex_values(lp, th, fi, G, order); diag['lps'][r_] += n_; diag['fail'][r_] += stt == 'fail'
                diag['lex_relaxed'] += stt == 'relaxed'
            elif r_ == 'mid':
                v, n_, stt = mid_values(lp, th, fi, G); diag['lps'][r_] += n_; diag['fail'][r_] += stt != 'ok'
            else:
                v, info = centre_values(lp, th, fi, G); diag['centre'].append(info)
                diag['lps'][r_] += 1 if info.get('flag') != 'fixed' else 0
                diag['fail'][r_] += info.get('flag') not in ('converged', 'fixed')
            diag['time'][r_] += time.perf_counter() - t0
            out[r_][m] = v
    return out, diag
