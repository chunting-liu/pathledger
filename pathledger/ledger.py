"""Assembly of the path-attribution ledger (interval shares, certified jump splits and joint items)."""
import numpy as np


class Hierarchy:
    """Reporting hierarchy: node names, level labels, parent index (-1 for the root); indicator weights are columns of G."""
    def __init__(s, names, levels, parent):
        s.names = list(names); s.levels = list(levels); s.parent = list(parent)
    def ancestors(s, a):
        out = []; p = s.parent[a]
        while p >= 0: out.append(p); p = s.parent[p]
        return out
    def finest_identifiable(s, a, ident):
        if ident[a]: return a
        for p in s.ancestors(a):
            if ident[p]: return p
        return None


def ident_flags(sw, tau):
    E0, E1, ints = sw['E0'], sw['E1'], sw['intervals']
    q = len(E0.res_id)
    unc = lambda X: getattr(X, 'uncert', np.zeros(q, bool))
    ends = (E0.res_id <= tau) & (E1.res_id <= tau) & ~unc(E0) & ~unc(E1)
    on_int = np.ones(q, bool)
    for I in ints: on_int &= (I.res_id <= tau) & ~unc(I)
    return ends & on_int, ends, on_int


def ledger(sw, G, tau=1e-7, delta=0.0, jtol=1e-7):
    """Ledger of every path-identifiable indicator.  Returns dict with per-indicator shares, joint items, joint share,
    amplifications, exactness error; plus path-identifiability flags."""
    ints, bps, D = sw['intervals'], sw['breakpoints'], sw['D']
    E0, E1 = sw['E0'], sw['E1']
    k = len(D); q = G.shape[1]
    pid, ends, on_int = ident_flags(sw, tau)
    # merging window: breakpoints closer than delta form one cluster; inner intervals and all their jumps become one item
    nb = len(bps); cluster = [-1] * nb; inner = set()
    if delta > 0 and nb > 1:
        cid = 0; b = 0
        while b < nb:
            e = b
            while e + 1 < nb and bps[e + 1].t - bps[e].t < delta: e += 1
            if e > b:
                for u in range(b, e + 1): cluster[u] = cid
                for jj in range(bps[b].j, bps[e].j): inner.add(jj)
                cid += 1
            b = e + 1
    res = {}
    for a in range(q):
        if not pid[a]: continue
        sh = np.zeros(k); joint = []; abs_int = 0.0; abs_split = 0.0; lams = []
        scale = max(1.0, abs(E0.g[a]), abs(E1.g[a]))
        jt = jtol * scale
        merged = {}
        for jj, I in enumerate(ints):
            ch = float(I.g1[a] - I.g0[a])
            if jj in inner:
                merged.setdefault(('int', jj), ch); continue
            if I.regular:
                s_ = I.dF[a] * D * (I.t1 - I.t0); sh += s_; abs_int += abs(ch)
            elif abs(ch) > jt:
                joint.append(('I%d' % jj, ch, 'irregular'))
        for u, b in enumerate(bps):
            J = float(b.J[a])
            if cluster[u] >= 0:
                merged.setdefault(('cl', cluster[u]), 0.0); merged[('cl', cluster[u])] += J; continue
            if abs(J) <= jt: continue
            L, R = ints[b.j - 1], ints[b.j]
            if b.push is not None and L.regular and R.regular:
                sh += J * b.push / b.push.sum(); abs_split += abs(J); lams.append((b.t, b.lam, J))
            else:
                joint.append(('t=%.6g' % b.t, J, 'breakpoint'))
        if merged:
            # attach inner interval changes to their cluster: one item per cluster
            tot_m = {}
            for key, v in merged.items():
                if key[0] == 'cl': tot_m[key[1]] = tot_m.get(key[1], 0.0) + v
            for key, v in merged.items():
                if key[0] == 'int':
                    jj = key[1]; cl = next(cluster[u] for u in range(nb) if bps[u].j == jj + 1 and cluster[u] >= 0)
                    tot_m[cl] = tot_m.get(cl, 0.0) + v
            for cl, v in tot_m.items():
                if abs(v) > jt: joint.append(('cluster%d' % cl, v, 'merged'))
        e0 = float(ints[0].g0[a] - E0.g[a]) if ints else 0.0
        e1 = float(E1.g[a] - ints[-1].g1[a]) if ints else 0.0
        for nm, v in (('end0', e0), ('end1', e1)):
            if abs(v) > jt: joint.append((nm, v, 'end'))
        total = float(E1.g[a] - E0.g[a])
        jsum = sum(v for _, v, _ in joint); jabs = sum(abs(v) for _, v, _ in joint)
        den = abs_int + abs_split + jabs
        res[a] = dict(shares=sh, joint=joint, total=total, exact_err=float(sh.sum() + jsum - total),
                      joint_share=(jabs / den if den > 0 else 0.0), lam=lams, abs_int=abs_int, abs_split=abs_split, abs_joint=jabs)
    return dict(pid=pid, ends=ends, on_int=on_int, items=res)
