"""tier-2 certification of the worked example (WE1) as the implementation runs it.
Runs the ledger on WE1 with the default step sequence (eps = 1e-2 * 2^-j, j = 0..11) and with the single step eps = 1e-3
quoted in the text, and records for the one breakpoint: t_b, tier, the step at which tier 2 passed, the number of
closure-membership points tested, the LP solves by kind (one closure-membership test = primal-part LP + dual-part LP), and
the ledger of the gas and coal totals.  usage: python we1_tier2_check.py OUT.json"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from pathledger import path_sweep, ledger, lp_counter
from instances.we import we1

out = {}
lp, th0, th1, G, names = we1()
for label, eps_seq in (('default_sequence', None), ('eps_1e-3_only', [1e-3]), ('eps_1e-1_only', [1e-1])):
    lp_counter.reset()
    sw = path_sweep(lp, th0, th1, G, eps_seq=eps_seq)
    L = ledger(sw, G); b = sw['breakpoints'][0]
    out[label] = dict(eps_seq=eps_seq if eps_seq is not None else [1e-2 * 0.5 ** j for j in range(12)],
                      n_breakpoints=len(sw['breakpoints']), t_b=b.t, tier=b.tier, reason=b.reason, eps_passed=b.eps,
                      tier2_points_tested=b.tier2_lps, push=(b.push / np.abs(b.push).sum()).tolist() if b.push is not None else None,
                      lam=b.lam, kink=b.kink, lp_solves_by_kind=dict(lp_counter.n), lp_solves_total=lp_counter.total(),
                      gas_total_shares=L['items'][2]['shares'].tolist(), coal_shares=L['items'][3]['shares'].tolist())
    print(label, json.dumps(out[label]))
json.dump(out, open(sys.argv[1], 'w'), indent=1)
