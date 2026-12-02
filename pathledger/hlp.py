"""Parametric LP container P(theta): min c(theta)'x s.t. A x = b(theta), x >= 0 (free columns allowed),
b(theta) = b0 + B theta, c(theta) = c0 + C theta; HiGHS (highspy) wrappers with one thread and recorded tolerances."""
import numpy as np, scipy.sparse as sp, highspy, time

INF = highspy.kHighsInf
FEAS_TOL = 1e-9          # primal and dual feasibility tolerance used for every method (recorded)
IPM_TOL = 1e-10


class Counter:
    def __init__(self): self.reset()
    def reset(self): self.n = {}; self.t = {}
    def add(self, kind, dt):
        self.n[kind] = self.n.get(kind, 0) + 1; self.t[kind] = self.t.get(kind, 0.0) + dt
    def total(self): return sum(self.n.values())
    def snapshot(self): return dict(n=dict(self.n), t={k: round(v, 4) for k, v in self.t.items()}, total=self.total())

lp_counter = Counter()


def _opts(h, config='dual', presolve='off', time_limit=600.0, seed=1):
    h.setOptionValue('output_flag', False); h.setOptionValue('threads', 1); h.setOptionValue('random_seed', seed)
    h.setOptionValue('primal_feasibility_tolerance', FEAS_TOL); h.setOptionValue('dual_feasibility_tolerance', FEAS_TOL)
    h.setOptionValue('time_limit', float(time_limit)); h.setOptionValue('presolve', presolve)
    if config in ('ipm', 'ipm_nox'):
        h.setOptionValue('solver', 'ipm'); h.setOptionValue('run_crossover', 'on' if config == 'ipm' else 'off')
        h.setOptionValue('ipm_optimality_tolerance', IPM_TOL)
    elif config == 'pdlp':
        h.setOptionValue('solver', 'pdlp')
    else:
        h.setOptionValue('solver', 'simplex')
        h.setOptionValue('simplex_strategy', 4 if config == 'primal' else 1)


def build_highs(cost, lb, ub, Acsc, rlo, rhi, config='dual', presolve='off', sense=1, time_limit=600.0, seed=1):
    """Return a Highs object holding the LP (A in CSC)."""
    h = highspy.Highs(); _opts(h, config, presolve, time_limit, seed)
    lp = highspy.HighsLp()
    A = sp.csc_matrix(Acsc)
    lp.num_col_ = A.shape[1]; lp.num_row_ = A.shape[0]
    lp.col_cost_ = np.asarray(cost, float) * sense; lp.col_lower_ = np.asarray(lb, float); lp.col_upper_ = np.asarray(ub, float)
    lp.row_lower_ = np.asarray(rlo, float); lp.row_upper_ = np.asarray(rhi, float)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = A.indptr.astype(np.int32); lp.a_matrix_.index_ = A.indices.astype(np.int32)
    lp.a_matrix_.value_ = A.data.astype(float)
    h.passModel(lp)
    return h


def run(h, kind='lp', robust=True):
    """run; if HiGHS does not return a definite optimal status (e.g. kUnknown after postsolve), re-run once without presolve."""
    t0 = time.perf_counter(); h.run(); st = h.getModelStatus()
    if robust and st != highspy.HighsModelStatus.kOptimal and h.getOptions().presolve != 'off':
        h.setOptionValue('presolve', 'off'); h.clearSolver(); h.run(); st = h.getModelStatus(); h.setOptionValue('presolve', 'on')
    lp_counter.add(kind, time.perf_counter() - t0)
    return st


OPT = highspy.HighsModelStatus.kOptimal
INFEAS = (highspy.HighsModelStatus.kInfeasible, highspy.HighsModelStatus.kUnboundedOrInfeasible)


class ParamLP:
    def __init__(s, A, b0, B, c0, C, free=None, name='lp', colnames=None, rownames=None):
        s.A = sp.csr_matrix(A, dtype=float); s.r, s.n = s.A.shape
        s.b0 = np.asarray(b0, float); s.c0 = np.asarray(c0, float)
        s.B = np.asarray(B, float).reshape(s.r, -1); s.C = np.asarray(C, float).reshape(s.n, -1)
        s.k = s.B.shape[1]; assert s.C.shape[1] == s.k
        s.free = np.zeros(s.n, bool) if free is None else np.asarray(free, bool)
        s.name = name; s.colnames = colnames; s.rownames = rownames
        s.Acsc = s.A.tocsc(); s.AT = s.A.T.tocsr()
    def b(s, th): return s.b0 + s.B @ np.asarray(th, float)
    def c(s, th): return s.c0 + s.C @ np.asarray(th, float)
    def lb(s): return np.where(s.free, -INF, 0.0)
    def size(s): return dict(rows=int(s.r), cols=int(s.n), nnz=int(s.A.nnz), k=int(s.k))


class Sol:
    __slots__ = ('status', 'x', 'y', 'rd', 'obj', 'cb', 'rb', 'config')


class Solver:
    """One selection rule = (configuration, formulation).  solve(theta) returns the plan in the ORIGINAL variables."""
    def __init__(s, lp, config='dual', presolve=None, warm=False, kind='sel', time_limit=600.0):
        s.lp = lp; s.config = config; s.kind = kind; s.warm = warm
        pre = presolve if presolve is not None else ('off' if warm else 'on')
        b = lp.b0; s.h = build_highs(lp.c0, lp.lb(), np.full(lp.n, INF), lp.Acsc, b, b, config, pre, time_limit=time_limit)
        s.idx_c = np.arange(lp.n, dtype=np.int32); s.idx_r = np.arange(lp.r, dtype=np.int32)

    def solve(s, th, basis=False):
        lp = s.lp; h = s.h
        b = lp.b(th); c = lp.c(th)
        h.changeColsCost(lp.n, s.idx_c, c); h.changeRowsBounds(lp.r, s.idx_r, b, b)
        if not s.warm: h.clearSolver()
        st = run(h, s.kind)
        o = Sol(); o.config = s.config
        if st != OPT and s.warm:
            h.clearSolver(); st = run(h, s.kind)
        if st != OPT:
            o.status = 'infeasible' if st in INFEAS else str(st); o.x = None; return o
        so = h.getSolution(); o.status = 'optimal'
        o.x = np.array(so.col_value); o.y = np.array(so.row_dual); o.rd = np.array(so.col_dual)
        o.obj = float(c @ o.x)
        if basis:
            bs = h.getBasis()
            if bs.valid:
                o.cb = np.array([q == highspy.HighsBasisStatus.kBasic for q in bs.col_status])
                o.rb = np.array([q == highspy.HighsBasisStatus.kBasic for q in bs.row_status])
            else:
                o.cb = None; o.rb = None
        return o


def solve_once(lp, th, config='dual'):
    return Solver(lp, config).solve(th)


# -------- equivalent reformulations: permutation, positive row scaling, redundant rows
class Reformulated(ParamLP):
    def __init__(s, base, kind, seed):
        rng = np.random.default_rng(seed)
        A = base.A.copy(); b0 = base.b0.copy(); B = base.B.copy(); c0 = base.c0.copy(); C = base.C.copy(); free = base.free.copy()
        r, n = A.shape
        colperm = np.arange(n); rowperm = np.arange(r)
        if 'scale' in kind:
            d = np.exp(rng.uniform(np.log(0.5), np.log(2.0), r))
            A = sp.diags(d) @ A; b0 = d * b0; B = d[:, None] * B
        if 'redundant' in kind:
            nr = 2; extra = []
            for _ in range(nr):
                i, j = rng.choice(r, 2, replace=False); extra.append((i, j))
            rows = [A[i] + A[j] for i, j in extra]
            A = sp.vstack([A] + rows).tocsr(); b0 = np.concatenate([b0, [b0[i] + b0[j] for i, j in extra]])
            B = np.vstack([B] + [B[i] + B[j] for i, j in extra])
            r = A.shape[0]
        if 'perm' in kind:
            colperm = rng.permutation(n); rowperm = rng.permutation(r)
            A = A[rowperm][:, colperm]; b0 = b0[rowperm]; B = B[rowperm]; c0 = c0[colperm]; C = C[colperm]; free = free[colperm]
        super().__init__(A, b0, B, c0, C, free, name=base.name + '|' + kind)
        s.colperm = colperm
        s.inv = np.argsort(colperm)        # x_orig = x_new[inv]


class ReformSolver(Solver):
    def __init__(s, base, kind, seed, config='dual', **kw):
        s.ref = Reformulated(base, kind, seed); super().__init__(s.ref, config, **kw); s.base = base
    def solve(s, th, basis=False):
        o = super().solve(th, basis=False)
        if o.x is not None:
            o.x = o.x[s.ref.inv]; o.rd = o.rd[s.ref.inv]; o.obj = float(s.base.c(th) @ o.x)
        return o


# The selection rules (solver configurations) used in the study.  Each is a tame vertex selection except ipm_nox.
CONFIGS = [('dual', None), ('primal', None), ('ipm', None), ('ipm_nox', None), ('dual', 'perm+scale'), ('dual', 'redundant')]


def make_solver(lp, cfg, seed=0):
    config, ref = cfg
    if ref is None: return Solver(lp, config)
    return ReformSolver(lp, ref, seed=1000 + seed, config=config)


def cfg_name(cfg): return cfg[0] + ('' if cfg[1] is None else '/' + cfg[1])
