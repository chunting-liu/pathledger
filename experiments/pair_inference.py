"""Pair-level inference for the revert-and-re-solve test and its robustness checks.

Unit of analysis: the scenario pair.  For each pair, cell (family x indicator level) and revert size (1 or 2 drivers),
the regret of each method is averaged over the SHARED indicator mask: the path-identifiable indicators with a
non-negligible change for which ledger, cube and one-at-a-time all return a ranking and the regret is defined.
Tests: Wilcoxon signed-rank over pairs (zero differences dropped, 'wilcox'), for ledger-cube and ledger-one-at-a-time in
the four benchmark cells and both revert sizes: 16 contrasts, Holm-corrected as one family.  Interval: percentile
bootstrap of the mean ledger-minus-cube difference, 10,000 resamples of pairs, seed 20261202.  The German pair is one
pair and is reported descriptively.

Robustness: the same statistics with the outcome and the oracle evaluated on the plans returned by
each other solver configuration at the reverted scenarios, and on the subset of indicators identifiable at every
hybrid scenario, where the outcome does not depend on the selected plan.  Also pair means by base network.

usage: python experiments/pair_inference.py [--tex out/revert_clustered.tex]
writes results/summary/pair_level.csv, pair_tests.csv, pair_robustness.csv, pair_by_network.csv
"""
import os, sys, json, glob, argparse, csv, numpy as np
from collections import defaultdict
from scipy.stats import wilcoxon

ROOT = os.environ.get('PATHLEDGER_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = os.path.join(ROOT, 'results'); OUT = os.path.join(R, 'summary'); os.makedirs(OUT, exist_ok=True)
SEED = 20261202; NBOOT = 10000
METHODS = ('ledger', 'cube', 'tornado')
CELLS = [('F1', 'agg', 'Power network, totals'), ('F1', 'unit', 'Power network, units'),
         ('F3', 'agg', 'NETGEN, sources'), ('F3', 'unit', 'NETGEN, arcs'), ('F2', 'agg', 'German 2021--22, totals'),
         ('F2b', 'agg', 'German 2022--23, totals')]


def load():
    recs = []
    for f in sorted(glob.glob(os.path.join(R, 'f1_case*.json'))):
        for r in json.load(open(f)).get('records', []): r['_F'] = 'F1'; r['_file'] = os.path.basename(f); recs.append(r)
    for f in sorted(glob.glob(os.path.join(R, 'f3_report_*.json'))):
        for r in json.load(open(f)).get('records', []): r['_F'] = 'F3'; r['_file'] = os.path.basename(f); recs.append(r)
    for fn, F in (('f2_main.json', 'F2'), ('f2_main_2223.json', 'F2b')):
        p = os.path.join(R, fn)
        if os.path.exists(p):
            r = json.load(open(p)).get('record')
            if r: r['_F'] = F; r['_file'] = fn; recs.append(r)
    return [r for r in recs if not r.get('unsolved') and 'revert' in r]


def pair_id(r):
    m = r['meta']; return '%s:%s:%s' % (r['_F'], m.get('case', m.get('pair')), m.get('seed', ''))


def pair_means(r, rows, size, mask=None):
    """mean regret per method over the shared mask; None if the mask is empty."""
    lv = np.array(r['levels']); out = defaultdict(lambda: defaultdict(list))
    for row in rows:
        a = row['ind']
        if mask is not None and a not in mask: continue
        level = 'unit' if lv[a] == 'unit' else 'agg'
        vals = []
        for m in METHODS:
            v = row.get(m)
            vals.append(None if not v else v.get('regret%d' % size))
        if any(v is None for v in vals): continue
        for m, v in zip(METHODS, vals): out[level][m].append(v)
    return {lvl: {m: float(np.mean(v)) for m, v in d.items()} | {'n_ind': len(d['ledger'])} for lvl, d in out.items()}


def holm(p):
    p = np.asarray(p, float); n = len(p); order = np.argsort(p); adj = np.empty(n); run = 0.0
    for i, j in enumerate(order):
        run = max(run, (n - i) * p[j]); adj[j] = min(1.0, run)
    return adj


def wil(x, y, tol=1e-9):
    """Wilcoxon signed-rank on paired pair means; differences within tol (numerical zeros, the same tolerance as the
    W/B/T counts) are set to zero and dropped ('wilcox')."""
    d = np.asarray(x, float) - np.asarray(y, float)
    d = np.where(np.abs(d) <= tol, 0.0, d)
    if not (d != 0).any(): return 1.0
    return float(wilcoxon(d, zero_method='wilcox').pvalue)


def boot_ci(d, rng):
    d = np.asarray(d, float); n = len(d)
    if n < 2: return (np.nan, np.nan)
    idx = rng.integers(0, n, (NBOOT, n)); m = d[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def analyse(recs, outcome='default', mask_fn=None):
    """returns per-pair table rows and per-cell statistics (pair means, W/B/T, tests, CI)."""
    per_pair = []
    for r in recs:
        rows = r['revert'] if outcome == 'default' else (r.get('revert_by_cfg') or {}).get(outcome)
        if rows is None: continue
        mask = mask_fn(r) if mask_fn else None
        for size in (1, 2):
            pm = pair_means(r, rows, size, mask)
            for lvl, d in pm.items():
                per_pair.append(dict(pair=pair_id(r), family=r['_F'], case=str(r['meta'].get('case', r['meta'].get('pair'))),
                                     seed=r['meta'].get('seed'), level=lvl, size=size, n_ind=d['n_ind'],
                                     ledger=d['ledger'], cube=d['cube'], tornado=d['tornado']))
    return per_pair


def cell_stats(per_pair, rng):
    stats = []; tests = []
    for F, lvl, label in CELLS:
        for size in (1, 2):
            rows = [p for p in per_pair if p['family'] == F and p['level'] == lvl and p['size'] == size]
            if not rows: continue
            L = np.array([p['ledger'] for p in rows]); C = np.array([p['cube'] for p in rows]); T = np.array([p['tornado'] for p in rows])
            d = L - C
            st = dict(label=label, family=F, level=lvl, size=size, pairs=len(rows), ledger=L.mean(), cube=C.mean(), tornado=T.mean(),
                      W=int((d > 1e-9).sum()), B=int((d < -1e-9).sum()), T=int((np.abs(d) <= 1e-9).sum()))
            if F not in ('F2', 'F2b'):
                st['ci'] = boot_ci(d, rng)
                for comp, Y in (('cube', C), ('tornado', T)):
                    tests.append(dict(label=label, size=size, comparison='ledger-' + comp, pairs=len(rows), mean_diff=float((L - Y).mean()), p_raw=wil(L, Y)))
            stats.append(st)
    if tests:
        adj = holm([t['p_raw'] for t in tests])
        for t, a in zip(tests, adj): t['p_holm'] = float(a)
    for st in stats:
        for t in tests:
            if t['label'] == st['label'] and t['size'] == st['size']:
                st['p_' + t['comparison']] = t['p_holm']; st['praw_' + t['comparison']] = t['p_raw']
    return stats, tests


def write_csv(name, rows):
    if not rows: return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(OUT, name), 'w', newline='') as fh:
        w = csv.DictWriter(fh, keys); w.writeheader(); [w.writerow({k: (json.dumps(v) if isinstance(v, (tuple, list)) else v) for k, v in r.items()}) for r in rows]


def tex_table(stats):
    f = lambda v: '%.3f' % v
    lines = [r'\setlength{\tabcolsep}{1.5pt}', r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrrrrrr}', r'\toprule',
             r'& & \multicolumn{5}{c}{First driver} & \multicolumn{5}{c}{First two drivers}\\',
             r'\cmidrule(lr){3-7}\cmidrule(lr){8-12}',
             r'Indicators & Pairs & Ledger & Cube & One at & W/B/T & CI & Ledger & Cube & One at & W/B/T & CI\\',
             r'& & & & a time & & & & & a time & & \\', r'\midrule']
    for F, lvl, label in CELLS:
        s = {st['size']: st for st in stats if st['family'] == F and st['level'] == lvl}
        if not s: continue
        cells = [label, str(s[1]['pairs'])]
        for size in (1, 2):
            st = s[size]; star = '$^{*}$' if st.get('p_ledger-cube', 1.0) < 0.05 else ''
            ci = '--' if F in ('F2', 'F2b') else '[%s, %s]' % (f(st['ci'][0]), f(st['ci'][1]))
            cells += [f(st['ledger']), f(st['cube']), f(st['tornado']), '%d/%d/%d%s' % (st['W'], st['B'], st['T'], star), ci]
        lines.append(' & '.join(cells) + r'\\')
    lines += [r'\bottomrule',
              r'\multicolumn{12}{l}{\footnotesize $^{*}$ Ledger and cube differ at the 5\% level (Wilcoxon signed-rank over pairs, Holm-corrected over 16 contrasts).}\\',
              r'\end{tabular*}']
    return '\n'.join(lines) + '\n'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tex', default=None); a = ap.parse_args()
    recs = load(); rng = np.random.default_rng(SEED)
    per_pair = analyse(recs)
    stats, tests = cell_stats(per_pair, rng)
    write_csv('pair_level.csv', per_pair); write_csv('pair_tests.csv', tests); write_csv('pair_cells.csv', stats)
    if a.tex: open(a.tex, 'w').write(tex_table(stats))
    # robustness: outcomes on the plans of every other configuration, and hybrid-identifiable indicators only
    rob = []
    cfgs = sorted({c for r in recs for c in (r.get('revert_by_cfg') or {})})
    variants = [('default', None)] + [(c, None) for c in cfgs] + [('default', 'hybrid-identifiable')]
    for cfg, sub in variants:
        mf = (lambda r: set(r.get('hybrid_ident_mask') or [])) if sub else None
        pp = analyse(recs, cfg, mf)
        st, _ = cell_stats(pp, np.random.default_rng(SEED))
        for s in st:
            rob.append(dict(outcome=cfg, subset=sub or 'all', label=s['label'], size=s['size'], pairs=s['pairs'], ledger=s['ledger'],
                            cube=s['cube'], tornado=s['tornado'], W=s['W'], B=s['B'], T=s['T'], ci=s.get('ci'), p_holm_cube=s.get('p_ledger-cube')))
    write_csv('pair_robustness.csv', rob)
    # pair means by base network (power networks)
    bynet = defaultdict(list)
    for p in per_pair:
        if p['family'] == 'F1': bynet[(p['case'], p['level'], p['size'])].append(p)
    write_csv('pair_by_network.csv', [dict(case=c, level=l, size=s, pairs=len(v), ledger=np.mean([x['ledger'] for x in v]),
                                           cube=np.mean([x['cube'] for x in v]), ledger_minus_cube_pairs_pos=sum(x['ledger'] > x['cube'] + 1e-9 for x in v))
                                      for (c, l, s), v in sorted(bynet.items())])
    for t in tests: print('%-24s size %d %-16s n=%d diff=%+.3f p=%.4f holm=%.4f' % (t['label'], t['size'], t['comparison'], t['pairs'], t['mean_diff'], t['p_raw'], t['p_holm']))


if __name__ == '__main__':
    main()
