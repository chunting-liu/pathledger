"""Comparators: hybrid-cube Shapley with the indicator rule (Lu and Borgonovo 2026) and with penalty completion
(Ziliaskopoulos et al. 2026), refined-grid Shapley (exact lattice sum for small k*m; Monte-Carlo monotone lattice walks),
one-at-a-time (tornado), the end-to-end difference, the ungated path formula on a solver's plans, and extreme selections."""
import numpy as np, itertools, math, scipy.sparse as sp
from scipy.special import gammaln
from .hlp import ParamLP, Solver, make_solver
from .face import face_argopt


def hybrids(th0, th1, mv):
    idx = np.nonzero(mv)[0]; k = len(idx); out = []
    for mask in range(1 << k):
        th = th0.copy()
        for q, i in enumerate(idx):
            if mask >> q & 1: th[i] = th1[i]
        out.append(th)
    return idx, out


def cube_eval(solver, th0, th1, G, mv, extra=None):
    """values g'x at all 2^k hybrids; NaN where infeasible.  Also the optimal cost."""
    idx, H = hybrids(th0, th1, mv)
    q = G.shape[1]; V = np.full((len(H), q), np.nan); cost = np.full(len(H), np.nan); X = []
    for m, th in enumerate(H):
        o = solver.solve(th)
        if o.x is not None:
            V[m] = G.T @ o.x; cost[m] = o.obj
    return idx, V, cost


def shapley_indicator(v, k):
    """Shapley over driver orders whose hybrids are all solvable (v: 2^k array with NaN for infeasible).
    Exact via chain counting: phi_i = sum_S f(S) g(S+i) [v(S+i)-v(S)] / f(N)."""
    nS = 1 << k; feas = ~np.isnan(v)
    f = np.zeros(nS); g = np.zeros(nS)
    f[0] = 1.0 if feas[0] else 0.0
    for S in range(1, nS):
        if not feas[S]: continue
        f[S] = sum(f[S ^ (1 << i)] for i in range(k) if S >> i & 1)
    full = nS - 1; g[full] = 1.0 if feas[full] else 0.0
    for S in range(full - 1, -1, -1):
        if not feas[S]: continue
        g[S] = sum(g[S | (1 << i)] for i in range(k) if not S >> i & 1)
    if f[full] == 0: return None, 0.0
    phi = np.zeros(k)
    for S in range(nS):
        if not feas[S] or f[S] == 0: continue
        for i in range(k):
            if S >> i & 1: continue
            T = S | (1 << i)
            if feas[T] and g[T] > 0: phi[i] += f[S] * g[T] * (v[T] - v[S])
    frac_orders = f[full] / math.factorial(k)
    return phi / f[full], frac_orders


def shapley_full(v, k):
    """standard Shapley on 2^k values (all feasible)."""
    phi = np.zeros(k)
    w = [math.factorial(s) * math.factorial(k - s - 1) / math.factorial(k) for s in range(k)]
    for S in range(1 << k):
        s = bin(S).count('1')
        for i in range(k):
            if S >> i & 1: continue
            phi[i] += w[s] * (v[S | (1 << i)] - v[S])
    return phi


def cube_shares(V, k):
    """indicator-rule Shapley for every column of V (2^k x q); returns (k x q), fraction of valid orders."""
    out = np.zeros((k, V.shape[1])); frac = 1.0
    if not np.isnan(V).any():
        for a in range(V.shape[1]): out[:, a] = shapley_full(V[:, a], k)
        return out, 1.0
    for a in range(V.shape[1]):
        p, frac = shapley_indicator(V[:, a], k)
        out[:, a] = np.nan if p is None else p
    return out, frac


def tornado(V, k):
    """one-at-a-time changes and the residual (singleton hybrids)."""
    base = V[0]; oat = np.array([V[1 << i] - base for i in range(k)])
    resid = (V[-1] - base) - np.nansum(oat, axis=0)
    return oat, resid


# ---------------- penalty completion
def penalty_lp(lp, M, mu=None):
    mu = np.ones(lp.r) if mu is None else np.asarray(mu, float)
    A = sp.hstack([lp.A, sp.identity(lp.r), -sp.identity(lp.r)]).tocsr()
    c0 = np.concatenate([lp.c0, M * mu, M * mu]); C = np.vstack([lp.C, np.zeros((2 * lp.r, lp.k))])
    free = np.concatenate([lp.free, np.zeros(2 * lp.r, bool)])
    P = ParamLP(A, lp.b0, lp.B, c0, C, free, name=lp.name + '|pen')
    P.n_orig = lp.n; P.mu = mu
    return P


def penalty_cube(lp, th0, th1, G, mv, M_list, config='dual'):
    """cube shares of the optimal cost (without and with the penalty term) and of indicators under penalty completion."""
    out = []
    idx, H = hybrids(th0, th1, mv); k = len(idx)
    for M in M_list:
        P = penalty_lp(lp, M); s = Solver(P, config)
        cost = np.full(len(H), np.nan); cost_np = np.full(len(H), np.nan); viol = np.zeros(len(H)); Vg = np.full((len(H), G.shape[1]), np.nan)
        for m, th in enumerate(H):
            o = s.solve(th)
            if o.x is None: continue
            x = o.x[:lp.n]; art = o.x[lp.n:]
            cost[m] = o.obj; cost_np[m] = float(lp.c(th) @ x); viol[m] = float(art.sum()); Vg[m] = G.T @ x
        sc = shapley_full(cost, k) if not np.isnan(cost).any() else None
        out.append(dict(M=M, cost_shares=None if sc is None else sc.tolist(),
                        cost_np_shares=None if np.isnan(cost_np).any() else shapley_full(cost_np, k).tolist(),
                        max_violation=float(viol.max()), n_violated=int((viol > 1e-7).sum()),
                        g_shares=None if np.isnan(Vg).any() else np.array([shapley_full(Vg[:, a], k) for a in range(G.shape[1])]).T))
    return out


# ---------------- refined grid
def refined_exact(f, k, m):
    """exact refined-grid Shapley shares of a lattice function f(xi) (vectorised over rows of xi in [0,1]^k)."""
    g = np.meshgrid(*[np.arange(m + 1)] * k, indexing='ij'); c = np.stack([x.ravel() for x in g], 1).astype(float); tot = c.sum(1)
    lp_ = gammaln(m + 1) * k - gammaln(c + 1).sum(1) - gammaln(m - c + 1).sum(1) - (gammaln(k * m + 1) - gammaln(tot + 1) - gammaln(k * m - tot + 1))
    pi = np.exp(lp_); fv = f(c / m); out = []
    for i in range(k):
        a = np.where(tot > 0, c[:, i] / np.maximum(tot, 1), 0.); b = np.where(tot < k * m, (m - c[:, i]) / np.maximum(k * m - tot, 1), 0.)
        out.append(float((pi * (a - b) * fv).sum()))
    return np.array(out)


def refined_mc(solver, th0, th1, G, mv, m, walks, seed=0, unsolvable_value=None):
    """Monte-Carlo refined-grid Shapley: random monotone lattice walks of k*m steps; shares = mean of the increments
    on each driver's steps.  Returns shares (k x q), standard errors, number of distinct lattice points solved."""
    idx = np.nonzero(mv)[0]; k = len(idx); D = th1 - th0
    rng = np.random.default_rng(seed); cache = {}; q = G.shape[1]
    def val(cnt):
        key = tuple(cnt)
        if key not in cache:
            th = th0.copy(); th[idx] = th0[idx] + (np.array(cnt) / m) * D[idx]
            o = solver.solve(th)
            cache[key] = (G.T @ o.x) if o.x is not None else (np.full(q, np.nan) if unsolvable_value is None else unsolvable_value)
        return cache[key]
    acc = np.zeros((walks, k, q))
    base = np.repeat(np.arange(k), m)
    for w in range(walks):
        order = rng.permutation(base); cnt = np.zeros(k, int); prev = val(cnt)
        for i in order:
            cnt[i] += 1; cur = val(cnt); acc[w, i] += cur - prev; prev = cur
    sh = acc.mean(0); se = acc.std(0, ddof=1) / np.sqrt(walks) if walks > 1 else np.zeros_like(sh)
    return sh, se, len(cache)


# ---------------- ungated path formula on the solver's plans (ablation A1 / solver-plan attribution)
def ungated_path(solver, sw, G, frac=1e-3):
    """Apply the ledger formula to the solver's returned plans without the identifiability gate: on each interval the change of
    f_s is split by central finite-difference gradients of f_s at the interval midpoint; jumps of f_s at breakpoints are split by
    the certified pushes; the rest (in-interval curvature, uncertified jumps, end changes) is a residual."""
    th0 = sw['E0'].th; D = sw['D']; mv = D != 0; idx = np.nonzero(mv)[0]
    k = len(D); q = G.shape[1]; sh = np.zeros((k, q)); resid = np.zeros(q)
    f = lambda t: G.T @ solver.solve(th0 + t * D).x
    ints = sw['intervals']; nsolves = 0
    fl = []
    for I in ints:
        L = I.t1 - I.t0; e = frac * L; tm = 0.5 * (I.t0 + I.t1)
        a = f(I.t0 + e); bb = f(I.t1 - e); nsolves += 2
        grad = np.zeros((k, q))
        for i in idx:
            h = 0.25 * L; thm = th0 + tm * D
            ep = np.zeros(k); ep[i] = h * D[i]
            up = solver.solve(thm + ep); dn = solver.solve(thm - ep); nsolves += 2
            if up.x is None or dn.x is None: continue
            grad[i] = (G.T @ up.x - G.T @ dn.x) / (2 * h)
        s_ = grad * (L - 2 * e)
        sh += s_; resid += (bb - a) - s_.sum(0)
        fl.append((a, bb))
    for b in sw['breakpoints']:
        J = fl[b.j][0] - fl[b.j - 1][1]
        if b.push is not None:
            sh += np.outer(b.push / b.push.sum(), J)
        else:
            resid += J
    f0 = G.T @ solver.solve(th0).x; f1 = G.T @ solver.solve(th0 + D).x; nsolves += 2
    resid += (fl[0][0] - f0) + (f1 - fl[-1][1])
    return sh, resid, f1 - f0, nsolves


def extreme_cube(lp, th0, th1, g, mv, sense):
    """cube values of g under the extreme selection minimising (sense=1) or maximising (sense=-1) g over the optimal face."""
    from .face import point_face
    idx, H = hybrids(th0, th1, mv); v = np.full(len(H), np.nan); s = Solver(lp, 'dual')
    for m, th in enumerate(H):
        pf = point_face(lp, th, s)
        if pf.P is None: continue
        x = face_argopt(lp, th, g, pf.P, sense)
        if x is not None: v[m] = float(g @ x)
    return v
