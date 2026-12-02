"""Read-only parser for MATPOWER .m case files (mpc.baseMVA, mpc.bus, mpc.gen, mpc.branch, mpc.gencost).
Parses text only; never executes the file. Usage: python -I read_matpower_m.py case.m"""
import re, sys
import numpy as np

def read_case(path):
    txt = open(path, encoding="utf8", errors="replace").read()
    txt = "\n".join(l.split("%", 1)[0] for l in txt.splitlines())
    out = {}
    m = re.search(r"mpc\.baseMVA\s*=\s*([-\d.eE+]+)\s*;", txt)
    out["baseMVA"] = float(m.group(1))
    for name in ("bus", "gen", "branch", "gencost"):
        m = re.search(r"mpc\.%s\s*=\s*\[(.*?)\]\s*;" % name, txt, re.S)
        rows = [r for r in m.group(1).replace(";", "\n").splitlines() if r.strip()]
        out[name] = np.array([[float(x) for x in r.split()] for r in rows])
    return out

if __name__ == "__main__":
    for p in sys.argv[1:]:
        c = read_case(p)
        print(p.split("/")[-1], {k: (v.shape if hasattr(v, "shape") else v) for k, v in c.items()})
