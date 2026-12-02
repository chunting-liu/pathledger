"""Summary statistics of the canonical-selection runs (results/canonical/canonical_*.json):
share of tie-dependent indicator evaluations at feasible hybrids, largest canonical spread over configurations and
formulations (relative to the indicator's largest change), German fuel totals under the three rules, the fraction of
nodes on which every rule differs from the ledger by more than 1 %, and the gas-price share of German hard coal."""
import os, json, glob, numpy as np
ROOT = os.environ.get('PATHLEDGER_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); R = os.path.join(ROOT, 'results', 'canonical')
def arr(x): return np.array([np.nan if v is None else v for v in x], float)
for F, pat in (('F1', 'canonical_f1_case*.json'), ('F3', 'canonical_f3_report_*.json'), ('F2', 'canonical_f2.json')):
    tie = 0; evals = 0; pairs_tie = 0; maxsp = 0.0; fails = 0; differ = {}; cnt = {}
    for f in sorted(glob.glob(os.path.join(R, pat))):
        for r in json.load(open(f))['records']:
            V = r['variants']; d0 = V.get('dual', next(iter(V.values())))
            q = len(r['levels']); nfeas = 2 ** r['k'] - d0['diag']['n_infeasible']
            tie += d0['diag']['tie_dependent_evals']; evals += nfeas * q; pairs_tie += d0['diag']['tie_dependent_evals'] > 0
            fails += sum(sum(v['diag']['fail'].values()) for v in V.values())
            ch = arr(r['solver_e2e_absmax']); sc = np.maximum(ch, 1e-9 * np.nanmax(ch))
            for ru in ('lex', 'centre', 'mid'):
                S = [np.array(V[v]['rules'][ru]['shares'], float) for v in V if ru in V[v]['rules']]
                if len(S) > 1:
                    S = np.stack(S); sp = np.nanmax(np.nanmax(S, 0) - np.nanmin(S, 0), 0) / sc
                    if np.nanmax(sp) > 1e-6: print('   spread', os.path.basename(f), ru, 'max %.3g' % np.nanmax(sp), 'n>1%%: %d' % int((sp > 0.01).sum()), 'levels', sorted(set(np.array(r['levels'])[sp > 0.01])))
                    maxsp = max(maxsp, float(np.nanmax(sp)))
            lv = np.array(r['levels']); pid = np.array(r['pid'], bool)
            led = r['ledger_shares']
            for i in range(q):
                if not pid[i] or str(i) not in led: continue
                L = np.array(led[str(i)], float)
                mv = np.array([j for j in range(len(L))])
                dif = all(np.nanmax(np.abs(np.array(d0['rules'][ru]['shares'], float)[:, i] - L[:len(np.array(d0['rules'][ru]['shares'])[:, i])])) / sc[i] > 0.01
                          for ru in d0['rules'])
                key = {'unit': 'unit', 'class': 'class', 'system': 'system', 'technology': 'fuel/source total', 'aggregate': 'fuel/source total'}.get(lv[i])
                if key is None: continue
                cnt[key] = cnt.get(key, 0) + 1; differ[key] = differ.get(key, 0) + dif
            if F == 'F2':
                nm = r['names']
                for name in ('Nuclear', 'Hard coal'):
                    a = nm.index(name)
                    print('  F2', name, {ru: [round(v / 1e6, 1) for v in np.array(d0['rules'][ru]['shares'], float)[:, a]] for ru in d0['rules']},
                          'e2e', {ru: round(d0['rules'][ru]['e2e'][a] / 1e6, 1) for ru in d0['rules']})
    print(F, 'tie-dependent evals %d of %d (%.2f%%) in %d pairs' % (tie, evals, 100 * tie / max(evals, 1), pairs_tie), 'max canonical spread %.2g' % maxsp, 'rule failures', fails)
    print('   every rule differs from ledger >1%:', {k: '%d/%d (%.1f%%)' % (differ[k], cnt[k], 100 * differ[k] / cnt[k]) for k in cnt})
