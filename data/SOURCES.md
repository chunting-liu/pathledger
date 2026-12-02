# Data sources

All inputs are public. They are not redistributed here; `data/fetch_data.sh` downloads them and checks
them against `data/SHA256SUMS` (the exact files used for the published results). Please cite the
sources and respect their terms of use.

| Folder | Source | Used for | Terms stated by the source |
|---|---|---|---|
| `pglib-opf/` | IEEE PES Power Grid Library, Optimal Power Flow (Babaeinejadsarookolaee et al., 2019), https://github.com/power-grid-lib/pglib-opf | DC dispatch instances (cases 57, 118, 300, 1354, 2383wp, 3012wp) | Data: CC BY 4.0 |
| `opsd-time-series-2020-10-06/` | Open Power System Data, Time series package, version 2020-10-06, https://data.open-power-system-data.org/time_series/ | German hourly load, wind and solar shapes (2019) | see the package page |
| `opsd-conventional-power-plants-2020-10-01/` | Open Power System Data, Conventional power plants, version 2020-10-01, https://data.open-power-system-data.org/conventional_power_plants/ | German unit list | see the package page; primary sources BNetzA and UBA |
| `ember-yearly/` | Ember, Yearly electricity data, https://ember-energy.org/data/yearly-electricity-data/ | annual residual demand, wind and solar energy | CC BY 4.0 |
| `dea-technology-data/` | Danish Energy Agency and Energinet, Technology Data for Generation of Electricity and District Heating, version 0019, https://ens.dk/en/analyses-and-statistics/technology-data-generation-electricity-and-district-heating | investment costs of new wind and solar | CC BY 4.0 |
| `dimacs-netgen/` | NETGEN generator (Klingman, Napier and Stutz, 1974), DIMACS archive, http://archive.dimacs.rutgers.edu/pub/netflow/generators/network/netgen/ | network-flow instances (standard problems 1-40) | C sources: copyright N. Schlenker (1989), see the source headers |
| `netlib-netgen/` | Netlib LP generators, NETGEN reference data, https://netlib.org/lp/generators/netgen | verification of the generator against the published problems | not stated |

Annual fuel and carbon prices of 2021 and 2022 (gas border price: BAFA; hard-coal and carbon prices:
the German coal importers' association VDKi, annual reports 2022 and 2023; carbon cross-check:
Umweltbundesamt press release 01/2023) enter `instances/germany.py` as constants, with the source of
each value given next to it.

Second real pair, 2022 to 2023 (`--pair 2223`): hard-coal border price and EUA settlement price from the VDKi annual
report 2024 (price table; the 2022 coal price is revised there from the provisional 326 to 376 EUR/t SKE, 2023: 213;
EUA 2023: 83.47 EUR). BAFA no longer publishes the annual gas border price for 2023; the 2023 level is the BAFA 2022
average (21,007.58 EUR/TJ) times the change of the Destatis import price index for natural gas, annual average 2023
versus 2022 (-48.0 %, Destatis press release PD24_039_614, 30 January 2024). Ember yearly data give 2023 generation.
