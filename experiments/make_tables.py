"""Write LaTeX table bodies for the configuration spread (spread.tex) and for path versus cube, jump split and
certification (pathcube.tex) from results/summary/summary.json (experiments/summarize.py) and print the underlying numbers.
usage: python experiments/make_tables.py --tables out"""
import os, json, argparse
ROOT = os.environ.get('PATHLEDGER_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
S = json.load(open(os.path.join(ROOT, 'results', 'summary', 'summary.json')))
FAM = [('F1', 'Power network'), ('F3', 'NETGEN'), ('F2', 'German model')]


def q1(F, sub, meth):
    for r in S['q1']:
        if r['family'] == F and r['level'] == 'unit|' + sub and r['method'] == meth: return r
    return None


def spread_tex():
    L = [r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrrrr@{}}', r'\toprule',
         r'& & & \multicolumn{2}{c}{Cube Shapley} & \multicolumn{2}{c}{One at a time} & \multicolumn{2}{c}{Solver output change}\\',
         r'\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}',
         r'Family & Units & $n$ & $>1\%$ & $>10\%$ & $>1\%$ & $>10\%$ & $>1\%$ & $>10\%$\\', r'\midrule']
    for F, name in FAM:
        for j, (sub, lab) in enumerate((('pid', 'path-identifiable'), ('nonpid', 'not path-identifiable'))):
            c, o, e = q1(F, sub, 'cube'), q1(F, sub, 'oat'), q1(F, sub, 'e2e')
            if c is None: continue
            L.append('%s & %s & %s & %.1f & %.1f & %.1f & %.1f & %.1f & %.1f\\\\' % (name if j == 0 else '', lab, '{:,}'.format(c['n']),
                     c['pct_gt1'], c['pct_gt10'], o['pct_gt1'], o['pct_gt10'], e['pct_gt1'], e['pct_gt10']))
    L += [r'\bottomrule', r'\end{tabular*}']
    return '\n'.join(L) + '\n'


def pathcube_tex():
    L = [r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrr@{}}', r'\toprule',
         r'& \multicolumn{2}{c}{Hybrid scenarios} & \multicolumn{2}{c}{Jump split} & \multicolumn{3}{c}{Breakpoints}\\',
         r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-8}',
         r'Family & infeasible & lose identifiability & jump share & ranking changes & tier 1/2/none & $\max\lambda_b$ & joint $>20\%$\\', r'\midrule']
    for F, name in FAM:
        a, b, c = S['q3'][F], S['q4'][F], S['q8'][F]
        L.append('%s & %d/%d & %s/%s (%d) & %.2f & %d/%d/%s & %s/%s/%d & %.1f & %d\\\\' % (
            name, a['pairs_with_infeasible_hybrid'], a['pairs'], '{:,}'.format(a['pid_nonident_at_hybrid']), '{:,}'.format(a['pid_tested']),
            a['pairs_with_pid_nonident_at_hybrid'], b['median_jump_share'], b['nodes_top2_change_equal'], b['nodes_top2_change_wta'], '{:,}'.format(b['nodes']),
            '{:,}'.format(c['tier1']), '{:,}'.format(c['tier2']), c['uncertified'], c['max_lam'], c['pairs_js_gt20']))
    L += [r'\bottomrule', r'\end{tabular*}']
    return '\n'.join(L) + '\n'


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--tables', required=True); a = ap.parse_args()
    open(os.path.join(a.tables, 'spread.tex'), 'w').write(spread_tex())
    open(os.path.join(a.tables, 'pathcube.tex'), 'w').write(pathcube_tex())
    print(json.dumps(dict(n_pairs=S['n_pairs'], q3=S['q3'], q4=S['q4'], q8=S['q8'], q6=S['q6']), indent=1))
