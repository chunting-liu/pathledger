"""Plot of LP solves per scenario pair against the number of drivers (ledger on NETGEN problems 16 and 27
and on the German model with seasonal demand drivers; exact cube for one configuration).
usage: python experiments/plot_cost.py --out out/cost_scaling.pdf"""
import os, json, glob, argparse, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = os.environ.get('PATHLEDGER_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); R = os.path.join(ROOT, 'results')
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args()
plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(figsize=(6.4, 3.8))
ks = np.arange(4, 13); ax.plot(ks, 2.0 ** ks, '--', color='#3a6ea5', lw=2, label='Exact cube ($2^k$ solves)')
for c, mk in ((16, 'o'), (27, 's')):
    pts = []
    for f in glob.glob(os.path.join(R, 'f3_scal_%d_k*.json' % c)):
        r = json.load(open(f))['records'][0]
        if r.get('unsolved'): continue
        pts.append((int(np.log2(len(r['cube_values_default']))), r['lp_path']['total']))
    pts.sort(); ax.plot(*zip(*pts), '-', marker=mk, color='#e07b39', lw=2, ms=7, label='Ledger, NETGEN problem %d' % c)
d = json.load(open(os.path.join(R, 'f2_kdrivers.json')))
pts = sorted((x['k'], x['lp_path']['total']) for x in d['kdrivers'])
ax.plot(*zip(*pts), ':', marker='^', color='#e07b39', lw=2.5, ms=7, label='Ledger, German model')
ax.set_yscale('log'); ax.set_xlabel('Number of drivers $k$'); ax.set_ylabel('LP solves per scenario pair')
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: '{:,.0f}'.format(v)))
ax.grid(True, color='#e5e5e5'); ax.legend(frameon=False, loc='lower right', fontsize=10)
fig.tight_layout(); fig.savefig(a.out)
