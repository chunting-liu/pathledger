#!/bin/bash
# Re-run the 104 reporting pairs (39 PGLib, 64 NETGEN, German 2021-2022) with the full certificates
# (all margin checks in Tier 1; column-scaled support thresholds with range-LP checks of marginal faces).
# One process per pair, P parallel processes, one thread each.  usage: bash scripts/run_all.sh [P]
cd "$(dirname "$0")/.."
P=${1:-14}; PY=${PY:-.venv/bin/python}
mkdir -p results logs
J=${JOBS:-logs/jobs.txt}; [ -n "$JOBS" ] || : > $J
add () { [ -n "$JOBS" ] || echo "$1|$2" >> $J; }
add f2_main "experiments/run_f2.py --part main --out results/f2_main.json"
for s in 101 102 103; do add f1_case3012wp_k_s$s "experiments/run_pairs.py --family f1 --cases 3012wp_k --seeds $s --out results/f1_case3012wp_k_s$s.json"; done
add f1_case2383wp_k_s101 "experiments/run_pairs.py --family f1 --cases 2383wp_k --seeds 101 --out results/f1_case2383wp_k_s101.json"
for s in 101 102 103 104 105; do add f1_case1354_pegase_s$s "experiments/run_pairs.py --family f1 --cases 1354_pegase --seeds $s --out results/f1_case1354_pegase_s$s.json"; done
for c in 300_ieee 118_ieee 57_ieee; do for s in $(seq 101 110); do
  add f1_case${c}_s$s "experiments/run_pairs.py --family f1 --cases $c --seeds $s --out results/f1_case${c}_s$s.json"; done; done
for p in 2 3 4 5 6 7 8 9 10 12 13 14 15 $(seq 17 35); do for s in 101 102; do
  add f3_report_${p}_$s "experiments/run_pairs.py --family f3 --cases $p --seeds $s --out results/f3_report_${p}_$s.json"; done; done
echo "$(wc -l < $J) jobs"
run_one () { name=${1%%|*}; cmd=${1#*|}; [ -s results/$name.json ] && grep -q '"records"\|"record"' results/$name.json && [ -z "$FORCE" ] && exit 0
  $PY -u $cmd > logs/$name.log 2>&1; echo "$name exit $?" >> logs/done.txt; }
export -f run_one; export PY
tr '\n' '\0' < $J | xargs -0 -P $P -I{} bash -c 'run_one "$@"' _ {}
echo ALL_DONE >> logs/done.txt
