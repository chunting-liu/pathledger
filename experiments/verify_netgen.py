"""Verify the locally built NETGEN generator against the published optimal values of Netlib problems 101-150."""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from instances.netgen import netlib_data0, generate, solve_value
probs, opt = netlib_data0(); out = []
for p in sorted(probs):
    seed, v = probs[p]; t0 = time.time()
    try:
        net = generate(seed, p, v)
    except Exception as ex:
        out.append(dict(problem=p, generated=False, error=str(ex), published=opt[p], match=False)); print(p, 'generator error', ex, flush=True); continue
    val = solve_value(net); val2 = solve_value(net, sink_slack=True)
    out.append(dict(problem=p, generated=True, nodes=net['nodes'], arcs=int(len(net['tail'])), highs_equality=val, highs_ampl_reading=val2, published=opt[p],
                    match=(val is not None and abs(val - opt[p]) <= 1e-6 * max(1, abs(opt[p]))) or (val2 is not None and abs(val2 - opt[p]) <= 1e-6 * max(1, abs(opt[p]))),
                    time=time.time() - t0))
    print(p, out[-1]['match'], val, val2, opt[p], flush=True)
json.dump(dict(n=len(out), n_generated=sum(o['generated'] for o in out), n_match=sum(o['match'] for o in out), problems=out), open(sys.argv[1], 'w'), indent=1)
