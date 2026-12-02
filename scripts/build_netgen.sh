#!/bin/bash
# Build the NETGEN generator from the DIMACS archive sources (data/dimacs-netgen) in a separate directory.
# Marked local modifications: random() -> ng_random() (clash with the C library); MAXARCS 40000 -> 100000.
# Uses perl for the substitutions so that the script runs with GNU and BSD (macOS) tools alike.
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd); SRC=$ROOT/data/dimacs-netgen; B=${1:-$ROOT/build/netgen}
mkdir -p $B; cp $SRC/netgen.c $SRC/netgen.h $SRC/index.c $SRC/random.c $B/
cd $B
for f in netgen.c netgen.h index.c random.c; do perl -pi -e 's/\brandom\(/ng_random(/g' $f; done
perl -pi -e 's/#define MAXARCS  40000/#define MAXARCS  100000\t\/* local build: raised from 40000 (marked modification) *\//' netgen.h
gcc -O -DDIMACS -w -std=gnu89 -o netgen netgen.c index.c random.c
echo built $B/netgen
