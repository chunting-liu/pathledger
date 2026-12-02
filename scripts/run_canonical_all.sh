#!/bin/bash
# Canonical-selection cube on all reporting pairs; one process per pair.
cd "$(dirname "$0")/.."; P=${1:-12}; PY=${PY:-.venv/bin/python}
J=logs/canonical/jobs.txt; : > $J
echo "f2|experiments/run_canonical.py --family f2 --base results/f2_main.json --variants dual dual/perm+scale dual/redundant --variant_rules dual/perm+scale=lex,centre dual/redundant=lex,centre --out results/canonical/canonical_f2.json" >> $J
for f in results/f1_case*.json results/f3_report_*.json; do b=$(basename $f .json); fam=${b:0:2}
  echo "$b|experiments/run_canonical.py --family $fam --base $f --out results/canonical/canonical_$b.json" >> $J; done
run_one () { name=${1%%|*}; cmd=${1#*|}; $PY -u $cmd > logs/canonical/$name.log 2>&1; echo "$name exit $?" >> logs/canonical/done.txt; }
export -f run_one; export PY
tr '\n' '\0' < $J | xargs -0 -P $P -I{} bash -c 'run_one "$@"' _ {}
echo ALL_DONE >> logs/canonical/done.txt
