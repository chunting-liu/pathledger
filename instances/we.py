"""Worked examples: WE1 (two identical gas units and a coal unit) and the path-versus-cube dispatch family."""
import numpy as np
from pathledger.hlp import ParamLP


def we1():
    """columns p1 p2 pc s1 s2 sc; rows: p1+p2+pc = d; p1+s1 = 50; p2+s2 = 50; pc+sc = 100.  drivers (p_g, p_c, d)."""
    A = np.array([[1, 1, 1, 0, 0, 0], [1, 0, 0, 1, 0, 0], [0, 1, 0, 0, 1, 0], [0, 0, 1, 0, 0, 1]], float)
    b0 = np.array([0, 50, 50, 100.]); B = np.zeros((4, 3)); B[0, 2] = 1
    c0 = np.array([0, 0, 25, 0, 0, 0.]); C = np.zeros((6, 3)); C[0] = C[1] = [2, 0.4, 0]; C[2] = [0, 0.9, 0]
    lp = ParamLP(A, b0, B, c0, C, name='WE1')
    G = np.zeros((6, 4)); G[0, 0] = 1; G[1, 1] = 1; G[0, 2] = G[1, 2] = 1; G[2, 3] = 1   # G1, G2, gas total, coal
    return lp, np.array([15., 25., 120.]), np.array([40., 80., 150.]), G, ['G1', 'G2', 'gas', 'coal']


def dispatch(Pc=100.0):
    """columns: wind, g1, g2, peak, s_w, s1, s2, s_p.  rows: wind+g1+g2+peak = d; wind+s_w = 100 w; g_u+s_u = 50; peak+s_p = Pc.
    drivers (d, w) from (160, 0.2) to (200, 0.8)."""
    A = np.zeros((5, 8)); A[0, :4] = 1
    for u in range(4): A[1 + u, u] = 1; A[1 + u, 4 + u] = 1
    b0 = np.array([0, 0, 50, 50, Pc]); B = np.zeros((5, 2)); B[0, 0] = 1; B[1, 1] = 100.0
    c0 = np.array([0, 50, 50, 100, 0, 0, 0, 0.]); C = np.zeros((8, 2))
    lp = ParamLP(A, b0, B, c0, C, name='dispatch_Pc%g' % Pc)
    G = np.zeros((8, 3)); G[1, 0] = 1; G[:, 1] = c0; G[1, 2] = G[2, 2] = 1          # G1, cost, gas total
    return lp, np.array([160., 0.2]), np.array([200., 0.8]), G, ['G1', 'cost', 'gas']
