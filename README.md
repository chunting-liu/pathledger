# pathledger: identifiable attribution of re-optimised linear programs

When the inputs of a linear program change (prices, demand, capacities) and the model is solved again,
analysts are asked how much of the change in the plan each input caused. Linear programs often have
many optimal plans, so an attribution computed from the plan the solver happens to return can change
with the solver, its settings or an equivalent reformulation of the model.

`pathledger` computes an attribution that does not have this problem. It follows the straight path
from the old to the new inputs, and splits a quantity of the plan among the drivers only where every
optimal plan agrees on it. At a point where the optimal plan changes structure, the jump is split by
each driver's push. Quantities on which optimal plans disagree are reported at the finest level of a
reporting hierarchy where they agree, such as a fuel total instead of single units. Every switch is
certified by solving linear programs only.

This repository contains the library, the instance generators, the comparators (Shapley values over
hybrid scenarios, with the solver's plan or with canonical selections on the optimal face) and the
scripts that run the benchmark experiments.

## Contents

| Path | What it is |
|---|---|
| `pathledger/` | the library: parametric sweep (`sweep.py`), identifiability tests on the optimal face (`face.py`), the ledger (`ledger.py`), comparators (`comparators.py`), canonical selections (`canonical.py`), HiGHS helpers (`hlp.py`) |
| `instances/` | worked examples (`we.py`), PGLib DC dispatch (`pglib_dc.py`, `read_matpower_m.py`), NETGEN network flows (`netgen.py`), German dispatch and investment model, 2021 to 2022 and 2022 to 2023 (`germany.py`) |
| `experiments/` | the study: paired runs on PGLib and NETGEN (`run_pairs.py`), the German case (`run_f2.py`), canonical-selection comparison (`run_canonical.py`), invariance re-checks, generator verification, summaries |
| `examples/` | small scripts for the worked example's certificate and the refined-grid divergence example |
| `tests/` | unit tests against the worked examples and edge cases |
| `data/` | `fetch_data.sh`, `SOURCES.md`, `SHA256SUMS` (the data themselves are downloaded, not stored here) |
| `scripts/build_netgen.sh` | builds the NETGEN generator from the DIMACS sources |

## Installation

Python 3.10 or newer.

```bash
pip install -r requirements.txt
bash data/fetch_data.sh          # downloads the public inputs and checks their checksums
bash scripts/build_netgen.sh     # needs gcc and perl; only for the network-flow instances
python -m pytest -q tests        # worked-example tests (no data needed)
```

The code finds the repository root automatically; set `PATHLEDGER_ROOT` to use another location for
`data/`, `build/` and `results/`.

## Running the experiments

Each script writes one JSON file with its results and the software environment. All LPs are solved
with HiGHS 1.16.0 on one thread.

```bash
mkdir -p results
# PGLib DC dispatch (reporting cases and seeds)
python experiments/run_pairs.py --family f1 --cases 57_ieee 118_ieee 300_ieee --seeds 101 102 103 --out results/f1_small.json
# NETGEN network flows (standard problems)
python experiments/run_pairs.py --family f3 --cases 2 3 4 5 --seeds 101 --out results/f3_transport.json
# German dispatch and investment model, 2021 to 2022
python experiments/run_f2.py --part main --out results/f2_main.json
python experiments/run_f2.py --part paths --out results/f2_paths.json      # path-order sensitivity
python experiments/run_f2.py --part robust --days 48 --out results/f2_robust_d48.json
# Shapley values over hybrid scenarios with canonical selections (lexicographic, analytic centre, midpoint)
python experiments/run_canonical.py --family f2 --base results/f2_main.json --out results/canonical_f2.json
# summary tables
python experiments/summarize.py
```

Full run: `bash scripts/run_all.sh 14` runs all 104 reporting pairs in parallel, and `bash scripts/run_cost.sh`
the driver-count sweep, the German seasonal-driver runs and the large NETGEN problems. Then:

```bash
python experiments/summarize.py                     # summary tables (results/summary)
python experiments/certificate_summary.py           # certificate counts, thresholds, invariance, discrepancies
python experiments/pair_inference.py --tex out/revert_clustered.tex   # pair-level tests, Holm, bootstrap
python experiments/make_tables.py --tables out                       # LaTeX tables of spread and path versus cube
python experiments/plot_cost.py --out out/cost_scaling.pdf           # LP solves against the number of drivers
python experiments/f2_withheld.py --out results/f2_withheld.json     # German end ranges of withheld units
python experiments/invariance_detail.py --pairs 300_ieee:109 --out results/f1_invariance_detail.json
```

The raw records of all runs are included in `results/` (one JSON file per run; canonical-selection runs in `results/canonical/`), and their summaries in `results/summary/`. `results/summary/pair_level.csv` has one row per scenario pair, cell and revert size with the shared-mask means;
`pair_tests.csv` the 16 contrasts with raw and Holm-adjusted p-values; `pair_robustness.csv` the same statistics with
outcomes from every solver configuration and on hybrid-identifiable indicators. Tier 1 checks every margin of the
tableau at the breakpoint; support thresholds are column-wise, and marginal faces are range-checked
(`tests/test_edge_cases.py` covers a three-region switch, row scaling and a formulation lift).

Run `python <script> -h` for all options. The large cases (PGLib 3012wp, NETGEN problems 36 to 40, the
German model with unit-specific costs) take from minutes to about an hour per pair on one core.

## Data

See `data/SOURCES.md` for the sources, versions and terms of use. The fuel and carbon price levels of
the German case are constants in `instances/germany.py`, each with its source.

## Licence

Code: MIT (see `LICENSE`). The input data keep the licences of their sources.
