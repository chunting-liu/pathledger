"""Regression tests for edge cases: a three-region switch that Tier 1 must not certify, a row-scaling case for the
support threshold, and an objective-preserving formulation lift."""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from pathledger import path_sweep, ledger
from pathledger.hlp import ParamLP


def three_region():
    """min (0, -u, -u/2 + z)'x  s.t. x1+x2+x3 = 1, x >= 0;  u = (th1+th2)/2, z = th1-th2;  path (-1,-1) -> (1,1)."""
    A = np.array([[1., 1., 1.]]); b0 = np.array([1.]); B = np.zeros((1, 2))
    c0 = np.zeros(3); C = np.array([[0, 0], [-.5, -.5], [.75, -1.25]])
    return ParamLP(A, b0, B, c0, C, name='three_region'), np.array([-1., -1.]), np.array([1., 1.]), np.eye(3)[:, [1]]


def test_three_region_not_split():
    lp, th0, th1, G = three_region()
    sw = path_sweep(lp, th0, th1, G); L = ledger(sw, G)
    assert len(sw['breakpoints']) == 1
    b = sw['breakpoints'][0]
    assert b.tier != 1, b.reason                       # third region touches the breakpoint: no Tier 1 certificate
    assert b.tier is None                               # Tier 2 also fails (the closures do not cover a ball)
    it = L['items'][0]
    assert np.allclose(it['shares'], 0) and it['joint'] and abs(it['total'] - 1) < 1e-9


def scaled(alpha):
    """x1 + 100 x2 = 100, x3 = 1e9 (row scaled by alpha), cost (0, 0, th); indicator x2, exact range [0, 1] on the path."""
    A = np.array([[1., 100., 0.], [0., 0., alpha]]); b0 = np.array([100., 1e9 * alpha]); B = np.zeros((2, 1))
    c0 = np.zeros(3); C = np.array([[0.], [0.], [1.]])
    return ParamLP(A, b0, B, c0, C, name='scaled'), np.array([0.]), np.array([1.]), np.eye(3)[:, [0, 1]]


def test_support_threshold_scale_free():
    for alpha in (1.0, 1e-5):
        lp, th0, th1, G = scaled(alpha)
        sw = path_sweep(lp, th0, th1, G); L = ledger(sw, G)
        assert not L['pid'][1], alpha                    # x2 varies on the optimal face: not path-identifiable
        assert not L['pid'][0], alpha


def lift(augmented):
    """x = 1 + th1 (objective 0); lifted by y1 + y2 = 1 with cost psi y1 and u - v = psi with cost v, psi = th2 - th1."""
    if not augmented:
        A = np.array([[1.]]); b0 = np.array([1.]); B = np.array([[1., 0.]]); c0 = np.zeros(1); C = np.zeros((1, 2))
        G = np.array([[1.]])
    else:   # columns x, y1, y2, u, v
        A = np.array([[1., 0, 0, 0, 0], [0, 1, 1, 0, 0], [0, 0, 0, 1, -1]])
        b0 = np.array([1., 1., 0.]); B = np.array([[1., 0.], [0, 0], [-1., 1.]])
        c0 = np.zeros(5); C = np.zeros((5, 2)); C[1] = [-1., 1.]; C[4] = [0., 0.]
        c0[4] = 1.0
        G = np.zeros((5, 1)); G[0, 0] = 1
    return ParamLP(A, b0, B, c0, C, name='lift'), np.array([0., 0.]), np.array([1., 1.]), G


def test_lift_changes_ledger_outside_class():
    """the lift preserves the recovered optimal sets and optimal values, but not the optimal partition: the ledger of the
    original formulation is (1, 0); on the lift the whole change is a joint item (irregular interval).  Share
    invariance holds for partition-preserving reformulations only."""
    lp, th0, th1, G = lift(False); L = ledger(path_sweep(lp, th0, th1, G), G)
    assert np.allclose(L['items'][0]['shares'], [1, 0])
    lp, th0, th1, G = lift(True); L = ledger(path_sweep(lp, th0, th1, G), G)
    assert np.allclose(L['items'][0]['shares'], [0, 0]) and abs(L['items'][0]['total'] - 1) < 1e-9
