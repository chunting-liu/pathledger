"""Certificate summary of the reporting runs: certificate counts with the full margin checks of Tier 1 against the
single-margin tableau test, uncertified indicators from the range check of marginal faces, row-space versus range-test
discrepancies relative to indicator level and change, invariance re-runs, tolerance sensitivity and unit counts.
usage: python experiments/certificate_summary.py  (writes results/summary/certificates.json)"""
import os, json, glob, numpy as np
from collections import defaultdict, Counter
ROOT = os.environ.get('PATHLEDGER_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = os.path.join(ROOT, 'results'); OUT = os.path.join(R, 'summary'); os.makedirs(OUT, exist_ok=True)
TAU = 1e-7


def load():
    fam = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(R, 'f1_case*.json'))):
        fam['F1'] += json.load(open(f)).get('records', [])
    for f in sorted(glob.glob(os.path.join(R, 'f3_report_*.json'))):
        fam['F3'] += json.load(open(f)).get('records', [])
    p = os.path.join(R, 'f2_main.json')
    if os.path.exists(p):
        r = json.load(open(p)).get('record')
        if r: fam['F2'].append(r)
    return fam


def arr(x): return np.array([np.nan if v is None else v for v in x], float)


def main():
    fam = load(); out = {}
    for F, recs in fam.items():
        o = dict(pairs=len(recs), unsolved=sum(1 for r in recs if r.get('unsolved')))
        tiers = Counter(); legacy = 0; legacy_kept = Counter(); push_diff = []; units = Counter(); unc = Counter()
        marg_pts = 0; rng_dis = []; inv = []; flips = Counter(); bp_status = Counter()
        for r in recs:
            if r.get('unsolved') or 'sweep' not in r: continue
            s = r['sweep']; lv = np.array(r['levels']); pid = np.array(s['pid'], bool)
            units['pid'] += int((pid & (lv == 'unit')).sum()); units['nonpid'] += int((~pid & (lv == 'unit')).sum())
            units['nonunit_pid'] += int((pid & (lv != 'unit')).sum()); units['nonunit_nonpid'] += int((~pid & (lv != 'unit')).sum())
            u = np.array(s.get('uncertified', [False] * len(lv)), bool)
            unc['total'] += int(u.sum()); unc['unit'] += int((u & (lv == 'unit')).sum()); unc['nonunit'] += int((u & (lv != 'unit')).sum())
            marg_pts += s.get('n_marginal_points', 0)
            for b in s['breakpoints']:
                if not b['relevant']: continue
                tiers[b['tier']] += 1
                if b.get('tier1_legacy'):
                    legacy += 1; legacy_kept[b['tier']] += 1
                    if b['tier'] is not None and b.get('push_legacy') and b.get('push'):
                        push_diff.append(float(np.max(np.abs(np.array(b['push_legacy']) - np.array(b['push'])))))
                    if b['tier'] is None: bp_status['legacy_now_uncertified_J'] = max(bp_status['legacy_now_uncertified_J'], b.get('J') or 0)
            for pt in (r.get('ranging') or {}).get('points', []):
                rng_dis.append(dict(n=pt['n'], agree=pt['agree'], max_range_rs_ident=pt.get('max_range_when_rs_ident')))
            for v in r.get('invariance') or []:
                inv.append(dict(variant=v['variant'], same_pid=v['same_pid'], max_rel=v['max_share_diff_rel'], max_abs=v['max_share_diff'], status=v['status']))
            mr = arr(s['maxres']); base = mr <= TAU
            for t in (1e-10, 1e-9, 1e-8, 1e-6, 1e-5, 1e-4): flips[str(t)] += int(((mr <= t) != base).sum())
        n_dec = sum(d['n'] for d in rng_dis); n_agree = sum(d['agree'] for d in rng_dis)
        o.update(tiers={str(k): v for k, v in tiers.items()}, legacy_tier1=legacy, legacy_tier1_now={str(k): v for k, v in legacy_kept.items()},
                 legacy_push_max_diff=max(push_diff) if push_diff else None, legacy_push_n_diff_gt_1e6=int(sum(d > 1e-6 for d in push_diff)),
                 units=dict(units), uncertified=dict(unc), marginal_points=marg_pts,
                 ranging=dict(decisions=n_dec, agree=n_agree, max_range_rs_ident=max([d['max_range_rs_ident'] or 0 for d in rng_dis], default=None)),
                 invariance=dict(runs=len(inv), same_pid=sum(v['same_pid'] for v in inv), max_rel=max([v['max_rel'] for v in inv], default=None),
                                 n_rel_gt_1e6=sum(v['max_rel'] > 1e-6 for v in inv), detail=[v for v in inv if v['max_rel'] > 1e-6 or not v['same_pid']]),
                 tau_flips=dict(flips), legacy_uncert_maxJ=bp_status.get('legacy_now_uncertified_J'))
        out[F] = o
    json.dump(out, open(os.path.join(OUT, 'certificates.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
