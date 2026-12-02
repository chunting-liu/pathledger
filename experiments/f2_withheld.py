"""German case: optimal-face range of every unit-level and technology-level indicator at the 2021
and 2022 scenarios (two ranging LPs per indicator and end), for a report entry of a withheld unit with its
finest identifiable ancestor.  usage: python experiments/f2_withheld.py --out results/f2_withheld.json"""
import sys, os, json, argparse, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from experiments.common import env_info, clean
from instances.germany import build, hierarchy, year_theta
from pathledger.face import face_range

ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args()
lp = build(days=24, blocks=4); G, H = hierarchy(lp)
out = dict(env=env_info(), names=H.names, levels=H.levels, parent=H.parent)
for y in (2021, 2022):
    lo, hi = face_range(lp, year_theta(y), G)
    out[str(y)] = dict(lo=lo, hi=hi)
json.dump(clean(out), open(a.out, 'w'))
