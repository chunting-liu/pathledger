"""Build the summary tables (CSV and JSON) from the recorded reporting runs.  Reads results/*.json written by recorded runs."""
import os as _os
_ROOT = _os.environ.get('PATHLEDGER_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import json, glob, os, sys, itertools, numpy as np, csv
from collections import Counter, defaultdict
from scipy.stats import wilcoxon
R = _os.path.join(_ROOT, 'results'); OUT = R + '/summary'; os.makedirs(OUT, exist_ok=True)
TAU = 1e-7


def load(pattern):
    recs = []
    for f in sorted(glob.glob(os.path.join(R, pattern))):
        d = json.load(open(f))
        for r in d.get('records', []): r['_file'] = os.path.basename(f); recs.append(r)
    return recs


def f2rec(name):
    p = os.path.join(R, 'f2_%s.json' % name)
    if not os.path.exists(p): return None
    d = json.load(open(p)); r = d.get('record')
    if r is not None: r['_file'] = os.path.basename(p)
    return d, r


fam = {'F1': load('f1_case*.json'), 'F3': [r for r in load('f3_report_*.json')]}
m2 = f2rec('main')
fam['F2'] = [m2[1]] if m2 and m2[1] else []
summary = dict(n_pairs={k: len(v) for k, v in fam.items()},
               n_unsolved={k: sum(1 for r in v if r.get('unsolved')) for k, v in fam.items()})


def arr(x): return np.array([np.nan if v is None else v for v in x], float)


def rows_to_csv(name, rows):
    if not rows: return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(OUT, name), 'w', newline='') as fh:
        w = csv.DictWriter(fh, keys); w.writeheader(); [w.writerow(r) for r in rows]


# ---------------- Q1 configuration spread
q1 = []; q1_tot = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0]))
for F, recs in fam.items():
    for r in recs:
        if r.get('unsolved') or 'spread' not in r: continue
        lv = np.array(r['levels']); s = r['sweep']; g0 = arr(s['g0']); g1 = arr(s['g1'])
        scale = 1.0 + np.maximum(np.abs(g0), np.abs(g1)); ch = arr(r['e2e_absmax'])
        for meth, sp_ in r['spread'].items():
            sp_ = arr(sp_)
            noise = np.maximum(1e-6 * scale, 1e-7 * np.nanmax(scale))      # numerical floor: relative to the largest indicator of the pair
            moving = sp_ > noise
            rel = np.where(ch > noise, sp_ / np.maximum(ch, 1e-300), np.where(moving, np.inf, 0.0))
            pidv = np.array(s['pid'], bool)
            for lvl in ('unit', 'class', 'technology', 'region', 'aggregate'):
                for pv, pm in (('all', np.ones(len(lv), bool)), ('pid', pidv), ('nonpid', ~pidv)):
                    m = (lv == lvl) & pm
                    if not m.any(): continue
                    c = q1_tot[(F, lvl + '|' + pv)][meth]; c[0] += int(m.sum()); c[1] += int((rel[m] > 0.01).sum()); c[2] += int((rel[m] > 0.10).sum()); c[3] += int(moving[m].sum())
        inv = r.get('invariance') or []
        q1.append(dict(family=F, case=r['meta'].get('case', r['meta'].get('pair')), seed=r['meta'].get('seed'),
                       ledger_invariance_max_rel=max([v['max_share_diff_rel'] for v in inv], default=None),
                       ledger_same_pid=all(v['same_pid'] for v in inv) if inv else None, n_variants=len(inv)))
rows = []
for (F, lvl), d in q1_tot.items():
    for meth, c in d.items():
        rows.append(dict(family=F, level=lvl, method=meth, n=c[0], moved_gt1pct=c[1], moved_gt10pct=c[2], moved_any=c[3],
                         pct_gt1=round(100 * c[1] / c[0], 2) if c[0] else None, pct_gt10=round(100 * c[2] / c[0], 2) if c[0] else None))
rows_to_csv('q1_spread_by_level_method.csv', rows); rows_to_csv('q1_ledger_invariance.csv', q1)
summary['q1'] = rows
summary['q1_ledger_invariance_max'] = max([x['ledger_invariance_max_rel'] for x in q1 if x['ledger_invariance_max_rel'] is not None], default=None)
summary['q1_ledger_same_pid_all'] = all(x['ledger_same_pid'] for x in q1 if x['ledger_same_pid'] is not None)

# ---------------- Q2 identifiable share, finest ancestor, certificate vs ranging
q2 = []; anc = defaultdict(Counter); rng_tot = defaultdict(lambda: [0, 0]); bridge = [0, 0]; rng_sep = defaultdict(list)
for F, recs in fam.items():
    for r in recs:
        if r.get('unsolved') or 'sweep' not in r or 'pid' not in r['sweep']: continue
        lv = np.array(r['levels']); pid = np.array(r['sweep']['pid'], bool); fin = r['sweep']['finest']
        row = dict(family=F, case=r['meta'].get('case', r['meta'].get('pair')), seed=r['meta'].get('seed'), N=r['sweep']['N'])
        for lvl in sorted(set(lv)):
            m = lv == lvl; row['pid_' + lvl] = int(pid[m].sum()); row['n_' + lvl] = int(m.sum())
        for a in np.nonzero(lv == 'unit')[0]:
            f_ = fin[a]; anc[F]['none' if f_ is None else lv[f_]] += 1
        for p in (r.get('ranging') or {}).get('points', []):
            rng_tot[F][0] += p['agree']; rng_tot[F][1] += p['n']
            if p['max_range_when_rs_ident'] is not None: rng_sep[(F, 'max_range_rs_ident')].append(p['max_range_when_rs_ident'])
            if p['min_range_when_rs_nonident'] is not None: rng_sep[(F, 'min_range_rs_nonident')].append(p['min_range_when_rs_nonident'])
        if 'bridge_check' in r: bridge[0] += r['bridge_check']['agree']; bridge[1] += r['bridge_check']['n']
        q2.append(row)
rows_to_csv('q2_identifiable_by_pair.csv', q2)
summary['q2'] = dict(finest_ancestor_of_units={F: dict(c) for F, c in anc.items()}, ranging_agree={F: v for F, v in rng_tot.items()},
                     ranging_separation={'%s|%s' % k: [min(v), max(v)] for k, v in rng_sep.items()}, bridge_agree=bridge)
lvl_tot = defaultdict(lambda: [0, 0])
for row in q2:
    for k, v in row.items():
        if k.startswith('pid_'): lvl_tot[(row['family'], k[4:])][0] += v; lvl_tot[(row['family'], k[4:])][1] += row['n_' + k[4:]]
summary['q2']['pid_share_by_level'] = {'%s|%s' % k: [v[0], v[1], round(100 * v[0] / v[1], 2)] for k, v in lvl_tot.items()}

# ---------------- Q3 path versus cube
q3 = []
for F, recs in fam.items():
    for r in recs:
        if r.get('unsolved') or 'comp' not in r: continue
        hi = r.get('hybrid_ident') or {}
        pen = r.get('penalty') or []
        slopes = None
        if len(pen) >= 2 and pen[-1]['cost_shares'] and pen[-2]['cost_shares']:
            slopes = ((arr(pen[-1]['cost_shares']) - arr(pen[-2]['cost_shares'])) / (pen[-1]['M'] - pen[-2]['M'])).tolist()
        q3.append(dict(family=F, case=r['meta'].get('case', r['meta'].get('pair')), seed=r['meta'].get('seed'),
                       n_infeasible_hybrids=r['comp']['dual']['n_infeasible'], n_hybrids=hi.get('n_hybrids'),
                       pid_tested=len(hi.get('idx', [])), pid_nonident_at_hybrid=hi.get('n_nonident_at_some'),
                       frac_valid_orders=r['comp']['dual']['frac_valid_orders'], penalty_slopes=slopes,
                       penalty_cost_shares={str(p['M']): p['cost_shares'] for p in pen} if pen else None))
rows_to_csv('q3_path_vs_cube.csv', q3)
summary['q3'] = {F: dict(pairs=sum(1 for x in q3 if x['family'] == F), pairs_with_infeasible_hybrid=sum(1 for x in q3 if x['family'] == F and x['n_infeasible_hybrids'] > 0),
                         pid_tested=sum(x['pid_tested'] for x in q3 if x['family'] == F),
                         pid_nonident_at_hybrid=sum(x['pid_nonident_at_hybrid'] or 0 for x in q3 if x['family'] == F),
                         pairs_with_pid_nonident_at_hybrid=sum(1 for x in q3 if x['family'] == F and (x['pid_nonident_at_hybrid'] or 0) > 0)) for F in fam}

# ---------------- Q4 ablations: jump share and alternative splits; ungated spread
q4 = []
for F, recs in fam.items():
    for r in recs:
        if r.get('unsolved') or 'sweep' not in r or 'items' not in r['sweep']: continue
        lv = np.array(r['levels']); bpush = {round(b['t'], 12): b['push'] for b in r['sweep']['breakpoints'] if b['push'] is not None}
        for a, it in r['sweep']['items'].items():
            a = int(a)
            if lv[a] == 'unit' or lv[a] == 'system': continue
            tot_abs = it['abs_int'] + it['abs_split'] + it['abs_joint']
            if tot_abs <= 0: continue
            sh = arr(it['shares']); k = len(sh)
            alt_eq = sh.copy(); alt_wta = sh.copy()
            mv = np.abs(sh) > 0
            for t, lam, J in it['lam']:
                p = bpush.get(round(t, 12))
                if p is None: continue
                p = arr(p); alt_eq -= J * p; alt_wta -= J * p
                nz = np.abs(p) > 0
                alt_eq[nz] += J / nz.sum(); alt_wta[int(np.argmax(np.abs(p)))] += J
            def top2(v): return tuple(np.argsort(-np.abs(v), kind='stable')[:2])
            q4.append(dict(family=F, case=r['meta'].get('case', r['meta'].get('pair')), seed=r['meta'].get('seed'), node=r['names'][a], level=lv[a],
                           jump_share=it['abs_split'] / tot_abs, joint_share=it['joint_share'],
                           lam_max=max([l for _, l, _ in it['lam']], default=None),
                           top2_changes_equal=top2(sh) != top2(alt_eq), top2_changes_wta=top2(sh) != top2(alt_wta)))
rows_to_csv('q4_jump_split_ablation.csv', q4)
summary['q4'] = {F: dict(nodes=sum(1 for x in q4 if x['family'] == F),
                         pairs_with_jump_share_ge5pct=len(set((x['case'], x['seed']) for x in q4 if x['family'] == F and x['jump_share'] >= 0.05)),
                         pairs=len(set((x['case'], x['seed']) for x in q4 if x['family'] == F)),
                         nodes_top2_change_equal=sum(x['top2_changes_equal'] for x in q4 if x['family'] == F),
                         nodes_top2_change_wta=sum(x['top2_changes_wta'] for x in q4 if x['family'] == F),
                         median_jump_share=float(np.median([x['jump_share'] for x in q4 if x['family'] == F])) if any(x['family'] == F for x in q4) else None,
                         max_lam=max([x['lam_max'] for x in q4 if x['family'] == F and x['lam_max'] is not None], default=None)) for F in fam}

# ---------------- Q5 revert-and-re-solve
q5rows = []; reg = defaultdict(lambda: defaultdict(list))
for F, recs in fam.items():
    for r in recs:
        if r.get('unsolved') or 'revert' not in r: continue
        lv = np.array(r['levels'])
        for row in r['revert']:
            a = row['ind']
            for meth in ('ledger', 'cube', 'tornado', 'ungated', 'refined'):
                v = row.get(meth)
                if not v: continue
                for kk in ('regret1', 'regret2'):
                    if v.get(kk) is not None: reg[(F, 'unit' if lv[a] == 'unit' else 'aggregate', kk)][meth].append((r['meta'].get('case', r['meta'].get('pair')), r['meta'].get('seed'), a, v[kk]))
tests = []
for key, d in reg.items():
    base = {(c, s, a): v for c, s, a, v in d.get('ledger', [])}
    for meth, lst in d.items():
        vals = [v for *_, v in lst]
        row = dict(family=key[0], level=key[1], which=key[2], method=meth, n=len(vals), mean_regret=float(np.mean(vals)), median_regret=float(np.median(vals)),
                   frac_zero=float(np.mean(np.array(vals) <= 1e-9)))
        if meth != 'ledger':
            pr = [(base[(c, s, a)], v) for c, s, a, v in lst if (c, s, a) in base]
            if pr:
                x = np.array(pr); dlt = x[:, 0] - x[:, 1]
                row['n_paired'] = len(pr); row['ledger_lower'] = int((dlt < -1e-9).sum()); row['ledger_higher'] = int((dlt > 1e-9).sum())
                try: row['wilcoxon_p'] = float(wilcoxon(x[:, 0], x[:, 1], zero_method='wilcox').pvalue) if (np.abs(dlt) > 1e-9).any() else 1.0
                except ValueError: row['wilcoxon_p'] = None
        tests.append(row)
rows_to_csv('q5_revert_regret.csv', tests); summary['q5'] = tests

# ---------------- Q6 cost
q6 = []
for F, recs in fam.items():
    for r in recs:
        if r.get('unsolved') or 'lp_path' not in r: continue
        k = int(np.log2(len(r['cube_values_default']))) if r.get('cube_values_default') else None
        q = len(r['names']); N = r['sweep']['N']
        q6.append(dict(family=F, case=r['meta'].get('case', r['meta'].get('pair')), seed=r['meta'].get('seed'), size_cols=r['size']['cols'], k=k, N=N,
                       lp_path=r['lp_path']['total'], time_path=r['time_path'], lp_cube_one_config=2 ** k if k is not None else None,
                       time_cube_one_config=r['comp']['dual']['time'], lp_ranging_everything=2 * q * (N + 2) + (N + 2),
                       **{'lp_' + kk: vv for kk, vv in r['lp_path']['n'].items()}))
# scalability runs
for f in sorted(glob.glob(os.path.join(R, 'f3_scal_*.json'))) + sorted(glob.glob(os.path.join(R, 'f3_large_reduced.json'))):
    for r in json.load(open(f)).get('records', []):
        FF = 'F3large' if os.path.basename(f) == 'f3_large_reduced.json' else 'F3scal'      # large problems 36-40, reduced protocol
        if r.get('unsolved') or 'lp_path' not in r: q6.append(dict(family=FF, file=os.path.basename(f), case=r['meta'].get('case'), unsolved=True)); continue
        k = int(np.log2(len(r['cube_values_default']))); q = len(r['names']); N = r['sweep']['N']
        q6.append(dict(family=FF, case=r['meta'].get('case'), seed=r['meta'].get('seed'), size_cols=r['size']['cols'], k=k, N=N, lp_path=r['lp_path']['total'],
                       time_path=r['time_path'], lp_cube_one_config=2 ** k, time_cube_one_config=r['comp']['dual']['time'],
                       lp_ranging_everything=2 * q * (N + 2) + (N + 2), **{'lp_' + kk: vv for kk, vv in r['lp_path']['n'].items()}))
rows_to_csv('q6_cost.csv', q6)
def sgm(x, s=1.0): x = np.asarray(x, float); return float(np.exp(np.mean(np.log(x + s))) - s)
summary['q6'] = {F: dict(pairs=sum(1 for x in q6 if x['family'] == F and not x.get('unsolved')),
                         median_lp_path=float(np.median([x['lp_path'] for x in q6 if x['family'] == F and not x.get('unsolved')])) if any(x['family'] == F and not x.get('unsolved') for x in q6) else None,
                         median_lp_cube=float(np.median([x['lp_cube_one_config'] for x in q6 if x['family'] == F and not x.get('unsolved')])) if any(x['family'] == F and not x.get('unsolved') for x in q6) else None,
                         sgm_time_path=sgm([x['time_path'] for x in q6 if x['family'] == F and not x.get('unsolved')]) if any(x['family'] == F and not x.get('unsolved') for x in q6) else None,
                         sgm_time_cube=sgm([x['time_cube_one_config'] for x in q6 if x['family'] == F and not x.get('unsolved')]) if any(x['family'] == F and not x.get('unsolved') for x in q6) else None)
                 for F in ('F1', 'F2', 'F3', 'F3scal', 'F3large')}

# ---------------- Q7 tolerance flips and merging windows
q7 = []
for F, recs in fam.items():
    for r in recs:
        if r.get('unsolved') or 'sweep' not in r or 'maxres' not in r['sweep']: continue
        lv = np.array(r['levels']); mr = arr(r['sweep']['maxres']); base = mr <= TAU
        tech = np.isin(lv, ['technology', 'class', 'region', 'aggregate', 'capacity'])
        row = dict(family=F, case=r['meta'].get('case', r['meta'].get('pair')), seed=r['meta'].get('seed'), n_tech=int(tech.sum()))
        for t in (1e-10, 1e-9, 1e-8, 1e-6, 1e-5, 1e-4):
            row['flips_tau_%g' % t] = int(((mr <= t) != base)[tech].sum()); row['flips_units_tau_%g' % t] = int(((mr <= t) != base)[lv == 'unit'].sum())
        for dl, m in (r.get('merge') or {}).items():
            js = [v['js'] for v in m.values()]; row['js_max_delta_%s' % dl] = max(js) if js else None
        row['js_max_delta_0'] = max([it['joint_share'] for a, it in r['sweep']['items'].items() if lv[int(a)] != 'unit'], default=None)
        q7.append(row)
rows_to_csv('q7_tau_delta.csv', q7)
summary['q7_tau'] = {F: dict(pairs=sum(1 for x in q7 if x['family'] == F), max_tech_flips_tau_1e9_to_1e5=max([max(x['flips_tau_1e-09'], x['flips_tau_1e-08'], x['flips_tau_1e-06'], x['flips_tau_1e-05']) for x in q7 if x['family'] == F], default=None),
                         tech_nodes=sum(x['n_tech'] for x in q7 if x['family'] == F)) for F in fam}

# ---------------- Q8 failure: certification tiers and joint shares
q8 = []
for F, recs in fam.items():
    for r in recs:
        if r.get('unsolved') or 'sweep' not in r or 'breakpoints' not in r['sweep']: continue
        bps = r['sweep']['breakpoints']; lv = np.array(r['levels'])
        rel = [b for b in bps if b.get('relevant')]
        js_nodes = [it['joint_share'] for a, it in r['sweep']['items'].items() if lv[int(a)] != 'unit']
        q8.append(dict(family=F, case=r['meta'].get('case', r['meta'].get('pair')), seed=r['meta'].get('seed'), B=len(bps), relevant=len(rel),
                       tier1=sum(1 for b in rel if b['tier'] == 1), tier2=sum(1 for b in rel if b['tier'] == 2), uncertified=sum(1 for b in rel if b['tier'] is None),
                       reasons=dict(Counter(b['reason'] for b in rel if b['tier'] is None)), tier2_points=sum(b['tier2_lps'] for b in bps),
                       max_js=max(js_nodes, default=0.0), any_js_gt20=any(j > 0.2 for j in js_nodes),
                       max_lam=max([b['lam'] for b in bps if b.get('lam') is not None], default=None),
                       max_push_vs_kink=max([b['push_vs_kink'] for b in bps if b.get('push_vs_kink') is not None and b['tier'] == 1], default=None)))
rows_to_csv('q8_certification.csv', q8)
summary['q8'] = {F: dict(pairs=sum(1 for x in q8 if x['family'] == F), relevant=sum(x['relevant'] for x in q8 if x['family'] == F),
                         tier1=sum(x['tier1'] for x in q8 if x['family'] == F), tier2=sum(x['tier2'] for x in q8 if x['family'] == F),
                         uncertified=sum(x['uncertified'] for x in q8 if x['family'] == F),
                         pairs_js_gt20=sum(x['any_js_gt20'] for x in q8 if x['family'] == F),
                         max_lam=max([x['max_lam'] for x in q8 if x['family'] == F and x['max_lam'] is not None], default=None),
                         max_push_vs_kink_tier1=max([x['max_push_vs_kink'] for x in q8 if x['family'] == F and x['max_push_vs_kink'] is not None], default=None)) for F in fam}

json.dump(summary, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1, default=lambda o: None)
print(json.dumps(summary, indent=1, default=lambda o: None)[:6000])

# ---------------- F2 case study parts
f2 = {}
EMBER = None
try:
    import pandas as pd
    e = pd.read_csv(_os.path.join(_ROOT, 'data', 'ember-yearly', 'release_generation_yearly_lower.csv'))
    d = e[(e['ISO 3 code'] == 'DEU') & (e.Year.isin([2021, 2022]))].pivot_table(index='Electricity source', columns='Year', values='Generation (TWh)')
    EMBER = {k: float(d.loc[k, 2022] - d.loc[k, 2021]) for k in ('Gas', 'Hard coal', 'Lignite', 'Coal', 'Solar', 'Wind', 'Nuclear')}
except Exception as ex:
    EMBER = {'error': str(ex)}
f2['ember_change_2021_2022_TWh'] = EMBER
mp = {'Natural gas': 'Gas', 'Hard coal': 'Hard coal', 'Lignite': 'Lignite', 'Coal (lignite + hard coal)': 'Coal', 'Nuclear': 'Nuclear'}
if m2 and m2[1]:
    d, r = m2; lv = np.array(r['levels']); names = r['names']; s = r['sweep']
    tab = []
    for a, it in s['items'].items():
        a = int(a)
        if lv[a] in ('technology', 'aggregate', 'capacity', 'system', 'class'):
            unit = 1e6 if lv[a] != 'capacity' else 1.0
            tab.append(dict(node=names[a], level=lv[a], total=it['total'] / unit, **{dn: v / unit for dn, v in zip(d['drivers'], it['shares'])},
                            joint_share=it['joint_share'], n_joint=it['njoint'], lam_max=max([l for _, l, _ in it['lam']], default=None),
                            ember_change=EMBER.get(mp.get(names[a])) if isinstance(EMBER, dict) else None))
    rows_to_csv('f2_main_ledger_technology.csv', tab)
    units = np.nonzero(lv == 'unit')[0]; pid = np.array(s['pid'], bool)
    spread_e2e = arr(r['spread']['e2e']); spread_cube = arr(r['spread']['cube'])
    withheld = [dict(unit=names[a], finest=names[s['finest'][a]] if s['finest'][a] is not None else None, e2e_spread_TWh=spread_e2e[a] / 1e6,
                     cube_spread_TWh=spread_cube[a] / 1e6) for a in units if not pid[a]]
    rows_to_csv('f2_main_withheld_units.csv', withheld)
    f2['main'] = dict(N=s['N'], B=s['B'], lp_path=r['lp_path'], time_path=r['time_path'], time_total=r['time_total'], size=r['size'],
                      pid_units=int(pid[units].sum()), units=len(units), withheld=len(withheld),
                      max_withheld_e2e_spread_TWh=max([w['e2e_spread_TWh'] for w in withheld], default=None),
                      max_withheld_cube_spread_TWh=max([w['cube_spread_TWh'] for w in withheld], default=None),
                      tiers=dict(Counter(str(b['tier']) for b in s['breakpoints'] if b.get('relevant'))))
cf = f2rec('counterfactual')
if cf:
    c = cf[0]['counterfactual']; res = c['result']
    f2['counterfactual'] = dict(coal21_TWh=c['coal21'] / 1e6, coal22_TWh=c['coal22'] / 1e6, best_grid=c['best_grid'],
                                result=None if res is None else dict(gas=res['gas'], carbon=res['carbon'], dist=res['dist'], coal_cf_TWh=res['coal_cf'] / 1e6,
                                                                     N=res['N'], breakpoints=res['breakpoints'],
                                                                     ledger={k: dict(gas_share_TWh=v['shares'][0] / 1e6, carbon_share_TWh=v['shares'][1] / 1e6, total_TWh=v['total'] / 1e6, js=v['js'])
                                                                             for k, v in res['ledger'].items() if k in ('Coal (lignite + hard coal)', 'Natural gas', 'Hard coal', 'Lignite')},
                                                                     cube={k: [x / 1e6 for x in v] for k, v in res['cube'].items() if k in ('Coal (lignite + hard coal)', 'Natural gas', 'Hard coal', 'Lignite')}))
pa = f2rec('paths')
if pa:
    P = pa[0]['paths']; lv = np.array(pa[0]['levels']); names = pa[0]['names']
    st = P[0]; nodes = [a for a in range(len(names)) if lv[a] in ('technology', 'aggregate') and st['pid'][a]]
    agree = []; rows = []
    for p in P[1:]:
        for a in nodes:
            s0 = arr([row[a] for row in st['shares']]); s1 = arr([row[a] for row in p['shares']])
            if np.isnan(s1).any() or not p['pid'][a] or np.abs(s0).max() < 1e-6 * max(1, np.abs(s0).sum()): continue
            same = int(np.argmax(np.abs(s0))) == int(np.argmax(np.abs(s1))); agree.append(same)
            rows.append(dict(path=p['path'], node=names[a], top_straight=pa[0]['drivers'][int(np.argmax(np.abs(s0)))], top_path=pa[0]['drivers'][int(np.argmax(np.abs(s1)))], same=same,
                             max_abs_diff_TWh=float(np.abs(s0 - s1).max() / 1e6)))
    rows_to_csv('f2_paths.csv', rows)
    f2['paths'] = dict(n_paths=len(P) - 1, comparisons=len(agree), top_driver_same=int(sum(agree)),
                       paths_with_any_top_change=len(set(r_['path'] for r_ in rows if not r_['same'])),
                       N=[p['N'] for p in P], lps=[p['lps'] for p in P])
kd = f2rec('kdrivers')
if kd:
    K = kd[0]['kdrivers']; names = kd[0]['names']; lv = np.array(kd[0]['levels'])
    base = K[0]; out = []
    for kr in K:
        add = {}
        for a in base['shares']:
            if a not in kr['shares'] or lv[int(a)] not in ('technology', 'aggregate'): continue
            dem = [i for i, nm in enumerate(kr['names']) if nm.startswith('demand')]
            dem0 = [i for i, nm in enumerate(base['names']) if nm.startswith('demand')]
            add[names[int(a)]] = float(sum(kr['shares'][a][i] for i in dem) - sum(base['shares'][a][i] for i in dem0)) / 1e6
        out.append(dict(k=kr['k'], N=kr['N'], lp_path=kr['lp_path']['total'], time_path=kr['time_path'], lp_cube=kr['lp_cube'], time_cube=kr['time_cube'],
                        demand_share_sum_minus_k7_TWh_max=max([abs(v) for v in add.values()], default=None), tiers=dict(Counter(str(t) for t in kr['tiers']))))
    rows_to_csv('f2_kdrivers.csv', out); f2['kdrivers'] = out
for nm in ('robust_d12', 'robust_d48'):
    rr = f2rec(nm)
    if rr and rr[1]:
        d, r = rr; lv = np.array(r['levels']); pid = np.array(r['sweep']['pid'], bool)
        tech = {r['names'][int(a)]: dict(total=it['total'] / 1e6, top=d['drivers'][int(np.argmax(np.abs(it['shares'])))], js=it['joint_share'])
                for a, it in r['sweep']['items'].items() if lv[int(a)] in ('technology', 'aggregate')}
        f2[nm] = dict(size=r['size'], N=r['sweep']['N'], nonid_units=int((~pid[lv == 'unit']).sum()), units=int((lv == 'unit').sum()), tech=tech, time=r['time_total'])
if m2 and m2[1]:
    r = m2[1]; lv = np.array(r['levels'])
    f2['main_tech'] = {r['names'][int(a)]: dict(total=it['total'] / 1e6, top=m2[0]['drivers'][int(np.argmax(np.abs(it['shares'])))], js=it['joint_share'])
                       for a, it in r['sweep']['items'].items() if lv[int(a)] in ('technology', 'aggregate')}
    f2['main_nonid_units'] = int((~np.array(r['sweep']['pid'], bool)[lv == 'unit']).sum())
summary['f2'] = f2
json.dump(summary, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1, default=lambda o: None)
