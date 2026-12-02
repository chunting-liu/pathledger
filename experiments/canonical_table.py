"""Summary table of the cube Shapley value with canonical selections, from results/canonical/canonical_*.json.
Per indicator, with scale = largest absolute end-to-end change over the solver configurations of the reporting run:
  solver cube moves   : largest range over the six solver configurations of any driver's cube share > 1 % of scale
  canonical moves     : for each rule, largest range over the tested configurations/formulations of any driver's share;
                        the largest over the rules > 1 % of scale
  rules differ        : largest difference of any driver's share between two rules (dual simplex run) > 1 % (or 10 %)
Indicators whose scale is below 1e-6 of the pair's largest indicator count as not moving.
usage: python experiments/canonical_table.py --tex out/canonical.tex"""
import os, json, glob, argparse, numpy as np
from collections import defaultdict
ROOT = os.environ.get('PATHLEDGER_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); R = os.path.join(ROOT, 'results', 'canonical')
GROUPS = {'unit': 'units', 'class': 'efficiency classes', 'technology': 'fuel/source totals', 'aggregate': 'fuel/source totals', 'system': 'system total'}
FAM = [('F1', 'Power network', 'canonical_f1_case*.json'), ('F3', 'NETGEN', 'canonical_f3_report_*.json'), ('F2', 'German model', 'canonical_f2.json')]


def arr(x): return np.array([np.nan if v is None else v for v in x], float)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tex', default=None); a = ap.parse_args()
    rows = []; extra = {}
    for F, name, pat in FAM:
        acc = defaultdict(lambda: defaultdict(int)); tie = 0; ev = 0
        for f in sorted(glob.glob(os.path.join(R, pat))):
            for r in json.load(open(f))['records']:
                if r.get('skipped'): continue
                lv = np.array(r['levels']); pid = np.array(r['pid'], bool)
                g0, g1 = arr(r['g0']), arr(r['g1']); lvl = 1.0 + np.maximum(np.abs(g0), np.abs(g1))
                noise = np.maximum(1e-6 * lvl, 1e-7 * np.nanmax(lvl))       # same numerical floor as summarize.py
                ch = arr(r['solver_e2e_absmax'])
                def rel(sp):                                                  # spread relative to the largest change
                    mv = sp > noise
                    return np.where(ch > noise, sp / np.maximum(ch, 1e-300), np.where(mv, np.inf, 0.0))
                ok = np.ones(len(lv), bool); sc = np.ones(len(lv))
                solver = rel(arr(r['solver_cube_spread']))
                V = r['variants']; rules = sorted(set().union(*[set(v['rules']) for v in V.values()]))
                canon = np.zeros(len(lv))
                for ru in rules:
                    S = [np.array(V[v]['rules'][ru]['shares'], float) for v in V if ru in V[v]['rules']]
                    if len(S) > 1: S = np.stack(S); canon = np.maximum(canon, rel(np.nanmax(np.nanmax(S, 0) - np.nanmin(S, 0), 0)))
                base = V.get('dual', next(iter(V.values())))['rules']
                def diff(r1, r2):
                    if r1 not in base or r2 not in base: return np.full(len(lv), np.nan)
                    return rel(np.nanmax(np.abs(np.array(base[r1]['shares'], float) - np.array(base[r2]['shares'], float)), 0))
                dlc, dlm, dcm = diff('lex', 'centre'), diff('lex', 'mid'), diff('centre', 'mid')
                dmax = np.nanmax(np.stack([dlc, dlm, dcm]), 0)
                tie += V.get('dual', next(iter(V.values())))['diag']['tie_dependent_evals']
                for i, l in enumerate(lv):
                    if l not in GROUPS: continue
                    key = (GROUPS[l], bool(pid[i]))
                    c = acc[key]; c['n'] += 1
                    if not ok[i]: continue
                    c['solver'] += solver[i] > 0.01; c['canon'] += canon[i] > 0.01
                    c['lc'] += dlc[i] > 0.01; c['lm'] += dlm[i] > 0.01; c['cm'] += dcm[i] > 0.01; c['d10'] += dmax[i] > 0.10
        extra[F] = dict(tie_dependent_evals=tie)
        order = [('units', False), ('units', True), ('efficiency classes', True), ('fuel/source totals', False), ('fuel/source totals', True), ('system total', True)]
        first = True
        for key in order:
            if key not in acc: continue
            c = acc[key]; n = c['n']; pct = lambda x: 100.0 * x / n if n else 0.0
            rows.append('%s & %s & %s & %s & %.1f & %.1f & %.1f & %.1f & %.1f & %.1f\\\\' % (name if first else '', key[0], 'yes' if key[1] else 'no', '{:,}'.format(n) if n >= 10000 else n,
                        pct(c['solver']), pct(c['canon']), pct(c['lc']), pct(c['lm']), pct(c['cm']), pct(c['d10'])))
            first = False
    tex = '\n'.join([r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lllrrrrrrr}', r'\toprule',
                     r'& & Path- & & \multicolumn{2}{c}{Moves by $>1\%$} & \multicolumn{3}{c}{Rules differ by $>1\%$} & Rules differ\\',
                     r'\cmidrule(lr){5-6}\cmidrule(lr){7-9}',
                     r'Family & Indicators & ident. & $n$ & solver cube & canonical & lex/centre & lex/mid & centre/mid & by $>10\%$\\', r'\midrule'] + rows +
                    [r'\bottomrule', r'\end{tabular*}']) + '\n'
    print(tex); print(extra)
    if a.tex: open(a.tex, 'w').write(tex)


if __name__ == '__main__':
    main()
