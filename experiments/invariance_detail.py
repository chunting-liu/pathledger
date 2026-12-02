"""Invariance re-runs with per-breakpoint certification detail for the power-network pairs whose shares differed:
for each re-run, which breakpoints change certification status and the size of their jumps.
usage: python experiments/invariance_detail.py --pairs 300_ieee:109 ... --out results/f1_invariance_detail.json"""
import sys, os, json, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from experiments.common import invariance, clean, env_info
from instances.pglib_dc import instance
ap = argparse.ArgumentParser(); ap.add_argument('--pairs', nargs='+', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
out = dict(env=env_info(), records=[])
for p in a.pairs:
    case, seed = p.split(':')
    lp, th0, th1, G, H, info = instance(case, int(seed))
    base = json.load(open('results/f1_case%s_s%s.json' % (case, seed)))['records'][0]
    big = lp.n > 4000
    variants = [('primal', None), ('dual', 'perm+scale'), ('dual', 'redundant')] if not big else [('dual', 'perm+scale')]
    out['records'].append(dict(pair=p, base_bps=[b for b in base['sweep']['breakpoints'] if b['relevant']],
                               runs=invariance(lp, th0, th1, G, base['sweep'], variants)))
    json.dump(clean(out), open(a.out, 'w'))
