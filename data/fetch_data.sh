#!/bin/bash
# Download the public input data into data/ and verify the SHA-256 checksums in data/SHA256SUMS.
# The data are not redistributed in this repository; see data/SOURCES.md for sources and licences.
set -e
cd "$(dirname "$0")"
get () { mkdir -p "$(dirname "$2")"; [ -s "$2" ] || curl -fL --retry 3 -o "$2" "$1"; }
PG=https://raw.githubusercontent.com/power-grid-lib/pglib-opf/master
for c in 57_ieee 118_ieee 300_ieee 1354_pegase 2383wp_k 3012wp_k; do get $PG/pglib_opf_case$c.m pglib-opf/pglib_opf_case$c.m; done
get https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv opsd-time-series-2020-10-06/time_series_60min_singleindex.csv
get https://data.open-power-system-data.org/conventional_power_plants/2020-10-01/conventional_power_plants_DE.csv opsd-conventional-power-plants-2020-10-01/conventional_power_plants_DE.csv
get https://files.ember-energy.org/public-downloads/generation/outputs/release_generation_yearly_lower.csv ember-yearly/release_generation_yearly_lower.csv
get https://ens.dk/media/8615/download "dea-technology-data/technology_data_for_el_and_dh - 0019.xlsx"
D=http://archive.dimacs.rutgers.edu/pub/netflow/generators/network/netgen
for f in netgen.c netgen.h index.c random.c problems.40; do get $D/$f dimacs-netgen/$f; done
get https://netlib.org/lp/generators/netgen netlib-netgen/netgen
echo "verifying checksums"
if sha256sum -c SHA256SUMS; then echo "all files match"; else
  echo "WARNING: some files differ from the versions used for the published results (sources may have been updated)."; fi
