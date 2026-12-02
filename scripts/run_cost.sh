#!/bin/bash
# Cost and scale runs: driver-count sweep on NETGEN problems 16 and 27 (k = 4..12),
# German model with demand split by season (k = 7, 8, 10), and the five large NETGEN problems 36-40 (reduced protocol).
cd "$(dirname "$0")/.."
P=${1:-10}; PY=${PY:-.venv/bin/python}
mkdir -p results logs
J=logs/jobs_cost.txt; : > $J
for p in 36 37 38 39 40; do echo "f3_large_$p|experiments/run_pairs.py --family f3 --cases $p --seeds 101 --scal --out results/f3_large_$p.json" >> $J; done
echo "f2_kdrivers|experiments/run_f2.py --part kdrivers --out results/f2_kdrivers.json" >> $J
for c in 16 27; do for kc in 9 7 5 3 1; do
  echo "f3_scal_${c}_k$kc|experiments/run_pairs.py --family f3 --cases $c --seeds 101 --scal --k_cost $kc --out results/f3_scal_${c}_k$kc.json" >> $J; done; done
run_one () { name=${1%%|*}; cmd=${1#*|}; $PY -u $cmd > logs/$name.log 2>&1; echo "$name exit $?" >> logs/done_cost.txt; }
export -f run_one; export PY
tr '\n' '\0' < $J | xargs -0 -P $P -I{} bash -c 'run_one "$@"' _ {}
echo ALL_DONE >> logs/done_cost.txt
