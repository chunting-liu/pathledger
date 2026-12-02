"""F2: German dispatch-and-investment LP for one year, built from public data (see data/SOURCES.md).
Standard form; drivers (k = 7): gas price [EUR/MWh_th], hard-coal price [EUR/MWh_th], EU carbon price [EUR/t], residual demand
[TWh], wind energy available [TWh], solar energy available [TWh], availability of the three nuclear units closed on 31 Dec 2021
[fraction].  Units of the same fuel and efficiency class have identical costs (technology aggregation), which creates the
structural ties the study measures."""
import os as _os
_ROOT = _os.environ.get('PATHLEDGER_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.cluster.vq import kmeans2
from pathledger.hlp import ParamLP
from pathledger.ledger import Hierarchy

DS = _os.path.join(_ROOT, 'data') + '/'
DRIVERS = ['gas_price', 'coal_price', 'carbon_price', 'demand', 'wind', 'solar', 'nuclear_closing']
TJ_MWH = 277.78                  # 1 TJ = 277.78 MWh (BAFA conversion)
TCE_MWH = 29.3076 / 3.6          # 1 tce = 29.3076 GJ = 8.141 MWh_th (VDKi definition)
# annual price levels from the cited sources (data/SOURCES.md; carbon cross-checked with the Umweltbundesamt auction average)
GAS_EUR_TJ = {2019: 4300.0, 2021: 7067.0, 2022: 21008.0}                       # BAFA border price, row "Gesamt"
COAL_EUR_TCE = {2019: 80.0, 2021: 119.0, 2022: 326.0}                           # VDKi, border-crossing price steam coal
EUA = {2019: 24.84, 2021: 53.41, 2022: 80.81}                                   # VDKi, EEX EUA settlement price
CLOSING = ['Brokdorf', 'Grohnde', 'Kernkraft Gundremmingen']                   # nuclear units closed 31 Dec 2021
# second pair, 2022 -> 2023.  Coal: VDKi Jahresbericht 2024, price table (2022 revised from the
# provisional 326 to 376 EUR/t SKE; 2023: 213); EUA 2023: VDKi Jahresbericht 2024, EEX EUA settlement price 83.47.
# Gas: BAFA stopped publishing the annual border price after 2022; the 2023 level is the BAFA 2022 average
# (21,007.58 EUR/TJ, ErdgasINFO Dezember 2022) times the change of the Destatis import price index for natural gas,
# annual average 2023 versus 2022 (-48.0 %, Destatis press release PD24_039_614 of 30 Jan 2024).
GAS_EUR_TJ_2223 = {2022: 21007.58, 2023: 21007.58 * (1.0 - 0.480)}
COAL_EUR_TCE_2223 = {2022: 376.0, 2023: 213.0}
EUA_2223 = {2022: 80.81, 2023: 83.47}
CLOSING_2023 = ['Isar 2', 'Kernkraftwerk Emsland', 'Gemeinschaftskernkraftwerk Neckarwestheim']   # closed 15 Apr 2023
AVAIL_2023 = 105.0 / 365.0                                                       # 1 Jan to 15 Apr 2023


def ember():
    e = pd.read_csv(DS + 'ember-yearly/release_generation_yearly_lower.csv')
    d = e[(e['ISO 3 code'] == 'DEU')]
    gen = d.pivot_table(index='Electricity source', columns='Year', values='Generation (TWh)')
    inten = d.pivot_table(index='Electricity source', columns='Year', values='Emissions intensity (gCO2e/kWh)')
    return gen, inten


def year_theta(year, pair='2122'):
    gen, _ = ember()
    g = gen[year]
    resid = g['Total generation'] - (g['Bioenergy'] + g['Hydro'] + g['Other renewables'] + g['Other fossil'])
    if pair == '2223':      # closure driver: availability of the three units closed on 15 April 2023
        return np.array([GAS_EUR_TJ_2223[year] / TJ_MWH, COAL_EUR_TCE_2223[year] / TCE_MWH, EUA_2223[year], resid, g['Wind'],
                         g['Solar'], 1.0 if year == 2022 else AVAIL_2023])
    return np.array([GAS_EUR_TJ[year] / TJ_MWH, COAL_EUR_TCE[year] / TCE_MWH, EUA[year], resid, g['Wind'], g['Solar'],
                     0.0 if year >= 2022 else 1.0])


def dea_params():
    d = pd.read_excel(DS + 'dea-technology-data/technology_data_for_el_and_dh - 0019.xlsx', 'alldata_long', header=1)
    d = d[d.est == 'ctrl']
    def get(ws, par, year=2020):
        v = d[(d.ws == ws) & (d.year == year) & (d.par.str.startswith(par))]['val']
        return float(v.iloc[0])
    out = dict(
        vom_coal=get('01 Coal CHP', 'Variable O&M (*total)'),
        vom_ccgt=get('05 Gas turb. CC, steam extract.', 'Variable O&M (*total)'),
        vom_ocgt=get('52 OCGT - Natural gas', 'Variable O&M (*total)'),
        # utility PV: the catalogue's first data year is 2025 (price year 2025)
        pv_inv=get('22 Utility-scale PV', 'Nominal investment (*total)', 2025), pv_fom=get('22 Utility-scale PV', 'Fixed O&M (*total)', 2025),
        pv_life=get('22 Utility-scale PV', 'Technical lifetime', 2025),
        won_inv=get('20 Onshore turbines', 'Nominal investment (*total)'), won_fom=get('20 Onshore turbines', 'Fixed O&M (*total)'),
        won_life=get('20 Onshore turbines', 'Technical lifetime'))
    return out


def rep_days(days, blocks, seed=0):
    ts = pd.read_csv(DS + 'opsd-time-series-2020-10-06/time_series_60min_singleindex.csv',
                     usecols=['utc_timestamp', 'DE_load_actual_entsoe_transparency', 'DE_wind_generation_actual',
                              'DE_solar_generation_actual', 'DE_solar_profile', 'DE_wind_onshore_profile'])
    ts['utc_timestamp'] = pd.to_datetime(ts['utc_timestamp'])
    y = ts[ts.utc_timestamp.dt.year == 2019].copy().reset_index(drop=True)
    y = y.interpolate(limit_direction='both')
    assert len(y) == 8760
    L = y['DE_load_actual_entsoe_transparency'].values.reshape(365, 24)
    W = y['DE_wind_generation_actual'].values.reshape(365, 24)
    S = y['DE_solar_generation_actual'].values.reshape(365, 24)
    PV = y['DE_solar_profile'].values.reshape(365, 24); WO = y['DE_wind_onshore_profile'].values.reshape(365, 24)
    feat = np.hstack([L / L.max(), W / W.max(), S / S.max()])
    rng = np.random.default_rng(seed)
    cent, lab = kmeans2(feat, days, seed=rng, minit='++')
    reps = []; wts = []
    for c in range(days):
        mem = np.nonzero(lab == c)[0]
        if len(mem) == 0: continue
        dd = ((feat[mem] - cent[c]) ** 2).sum(1); reps.append(int(mem[np.argmin(dd)])); wts.append(len(mem))
    reps = np.array(reps); wts = np.array(wts, float)
    hb = 24 // blocks
    def agg(X): return X[reps].reshape(len(reps), blocks, hb).mean(2).ravel()
    dur = np.repeat(wts * hb, blocks)                     # hours represented by each slice
    out = dict(dur=dur, load=agg(L), wind=agg(W), solar=agg(S), pv_cf=agg(PV), won_cf=agg(WO), reps=reps.tolist(), weights=wts.tolist())
    for key in ('load', 'wind', 'solar'):
        e = out[key] * dur; out['e_' + key] = e / e.sum()   # share of annual energy in each slice
    # check: annual energy shares of the representative days against the full year
    out['check_load_peak_ratio'] = float(out['load'].max() / L.max())
    return out


UNIT_PERTURB = 5e-4      # relative efficiency perturbation of the unit-specific-cost variant


def fleet(n_bins=3, min_unit_mw=100.0, unit_specific=False, closing=CLOSING, removed=()):
    """unit_specific=False: every unit of a fuel and efficiency class gets the class's capacity-weighted mean efficiency
    (technology aggregation, the reported model).  unit_specific=True : every unit of at least
    min_unit_mw keeps its own plant-list efficiency, multiplied by 1 + UNIT_PERTURB * (2 frac(j * phi) - 1), j = its row in
    the plant list, phi the golden ratio, so that units with equal listed efficiencies do not tie; merged small units keep
    the class mean."""
    p = pd.read_csv(DS + 'opsd-conventional-power-plants-2020-10-01/conventional_power_plants_DE.csv')
    q = p[(p.status == 'operating') & p.energy_source.isin(['Lignite', 'Hard coal', 'Natural gas', 'Nuclear'])].copy()
    q['eff'] = q.efficiency_data.fillna(q.efficiency_estimate)
    q['cap'] = q.capacity_net_bnetza
    units = []
    for fuel, g in q.groupby('energy_source'):
        if fuel == 'Nuclear':
            for _, r in g.iterrows():
                nm = str(r.name_bnetza).strip()
                if any(nm.startswith(c) for c in removed): continue
                units.append(dict(name=nm, fuel=fuel, bin=0, eff=float(r.eff), cap=float(r.cap),
                                  closing=any(nm.startswith(c) for c in closing)))
            continue
        qs = np.quantile(g.eff, np.linspace(0, 1, n_bins + 1)[1:-1])
        b = np.searchsorted(qs, g.eff.values, side='right')
        g = g.assign(bin=b)
        for bb, gb in g.groupby('bin'):
            eff_bin = float((gb.eff * gb.cap).sum() / gb.cap.sum())      # capacity-weighted mean efficiency of the class
            big = gb[gb.cap >= min_unit_mw]; small = gb[gb.cap < min_unit_mw]
            for _, r in big.iterrows():
                e_u = eff_bin
                if unit_specific:
                    j = int(p.index.get_loc(r.name)); e_u = float(r.eff) * (1.0 + UNIT_PERTURB * (2.0 * ((j * 0.6180339887498949) % 1.0) - 1.0))
                units.append(dict(name='%s|%s' % (r.name_bnetza, r.block_bnetza), fuel=fuel, bin=int(bb), eff=e_u, cap=float(r.cap), closing=False))
            if len(small):
                units.append(dict(name='%s small units class %d' % (fuel, bb), fuel=fuel, bin=int(bb), eff=eff_bin, cap=float(small.cap.sum()), closing=False))
    return pd.DataFrame(units)


def build(days=24, blocks=4, inv_cap_mw=10000.0, rate=0.04, n_bins=3, seed=0, invest=True, unit_specific=False, pair='2122'):
    rd = rep_days(days, blocks, seed); T = len(rd['dur']); dur = rd['dur']
    if pair == '2223':      # the units closed at the end of 2021 are gone; the closure driver acts on the 2023 closures
        fl = fleet(n_bins, unit_specific=unit_specific, closing=CLOSING_2023, removed=CLOSING)
    else:
        fl = fleet(n_bins, unit_specific=unit_specific)
    U = len(fl); dea = dea_params()
    gen, inten = ember()
    # fuel emission factors per MWh_th: Ember 2021 intensity per MWh_el times the capacity-weighted fleet efficiency
    ef_th = {}
    for fuel, key in (('Lignite', 'Lignite'), ('Hard coal', 'Hard coal'), ('Natural gas', 'Gas')):
        f = fl[fl.fuel == fuel]; eff_avg = float((f.eff * f.cap).sum() / f.cap.sum())
        ef_th[fuel] = inten.loc[key, 2021] / 1000.0 * eff_avg                  # t/MWh_th
    ef_th['Nuclear'] = 0.0
    vom = {'Lignite': dea['vom_coal'], 'Hard coal': dea['vom_coal'], 'Natural gas': dea['vom_ccgt'], 'Nuclear': 0.0}
    # columns: p (U*T) | s (U*T) | w, sw, v, sv (4*T) | [K_pv, sK_pv, K_won, sK_won, pvn (T), spvn (T), wn (T), swn (T)]
    k = 7; cols = []; ncol = 0
    def block(nm, size):
        nonlocal ncol; s = slice(ncol, ncol + size); ncol += size; return s
    P = block('p', U * T); S = block('s', U * T); W = block('w', T); SW = block('sw', T); V = block('v', T); SV = block('sv', T)
    if invest:
        KP = block('Kpv', 1); SKP = block('sKpv', 1); KW = block('Kwon', 1); SKW = block('sKwon', 1)
        PVN = block('pvn', T); SPVN = block('spvn', T); WN = block('wn', T); SWN = block('swn', T)
    n = ncol
    rows = []; vals = []; colsI = []; r = 0
    b0 = []; Bm = []
    def addrow(entries, rhs0, Brow):
        nonlocal r
        for c, v in entries: rows.append(r); colsI.append(c); vals.append(v)
        b0.append(rhs0); Bm.append(Brow); r += 1
    zero = np.zeros(k)
    for t in range(T):            # demand balance
        ent = [(P.start + u * T + t, 1.0) for u in range(U)] + [(W.start + t, 1.0), (V.start + t, 1.0)]
        if invest: ent += [(PVN.start + t, 1.0), (WN.start + t, 1.0)]
        Br = zero.copy(); Br[3] = 1e6 * rd['e_load'][t] / dur[t]; addrow(ent, 0.0, Br)
    for u in range(U):            # unit capacities
        for t in range(T):
            Br = zero.copy(); rhs = fl.cap[u]
            if fl.closing[u]: Br[6] = fl.cap[u]; rhs = 0.0
            addrow([(P.start + u * T + t, 1.0), (S.start + u * T + t, 1.0)], rhs, Br)
    for t in range(T):            # existing wind and solar availability
        Br = zero.copy(); Br[4] = 1e6 * rd['e_wind'][t] / dur[t]; addrow([(W.start + t, 1.0), (SW.start + t, 1.0)], 0.0, Br)
        Br = zero.copy(); Br[5] = 1e6 * rd['e_solar'][t] / dur[t]; addrow([(V.start + t, 1.0), (SV.start + t, 1.0)], 0.0, Br)
    if invest:
        addrow([(KP.start, 1.0), (SKP.start, 1.0)], inv_cap_mw, zero.copy()); addrow([(KW.start, 1.0), (SKW.start, 1.0)], inv_cap_mw, zero.copy())
        for t in range(T):
            addrow([(PVN.start + t, 1.0), (SPVN.start + t, 1.0), (KP.start, -rd['pv_cf'][t])], 0.0, zero.copy())
            addrow([(WN.start + t, 1.0), (SWN.start + t, 1.0), (KW.start, -rd['won_cf'][t])], 0.0, zero.copy())
    A = sp.csr_matrix((vals, (rows, colsI)), shape=(r, n))
    b0 = np.array(b0); B = np.array(Bm)
    c0 = np.zeros(n); C = np.zeros((n, k))
    for u in range(U):
        fu = fl.fuel[u]; e = fl.eff[u]
        sl = slice(P.start + u * T, P.start + (u + 1) * T)
        c0[sl] = dur * vom[fu]
        if fu == 'Natural gas': C[sl, 0] = dur / e
        if fu == 'Hard coal': C[sl, 1] = dur / e
        if fu != 'Nuclear': C[sl, 2] = dur * ef_th[fu] / e
    def crf(life): return rate / (1 - (1 + rate) ** (-life))
    if invest:
        c0[KP.start] = dea['pv_inv'] * 1e6 * crf(dea['pv_life']) + dea['pv_fom']
        c0[KW.start] = dea['won_inv'] * 1e6 * crf(dea['won_life']) + dea['won_fom']
    lp = ParamLP(A, b0, B, c0, C, name='germany_d%d_b%d%s' % (days, blocks, '_unit' if unit_specific else ''))
    lp.meta = dict(T=T, U=U, fleet=fl, dur=dur, slices=dict(P=P, S=S, W=W, V=V, **({'KP': KP, 'KW': KW, 'PVN': PVN, 'WN': WN} if invest else {})),
                   ef_th=ef_th, vom=vom, dea=dea, rep=rd, invest=invest, inv_cap_mw=inv_cap_mw, rate=rate)
    return lp


def hierarchy(lp):
    """unit energy (MWh) -> efficiency class -> technology -> system (energy from the modelled fleet); capacity investments as
    technology-level nodes under the system."""
    m = lp.meta; T, U, fl, dur, sl = m['T'], m['U'], m['fleet'], m['dur'], m['slices']; n = lp.n
    names, levels, parent, cols = [], [], [], []
    def add(nm, lv, par, w): names.append(nm); levels.append(lv); parent.append(par); cols.append(w); return len(names) - 1
    w = np.zeros(n)
    for u in range(U): w[sl['P'].start + u * T: sl['P'].start + (u + 1) * T] = dur
    w[sl['W']] = dur; w[sl['V']] = dur
    if m['invest']: w[sl['PVN']] = dur; w[sl['WN']] = dur
    root = add('system_energy', 'system', -1, w)
    tech = {}
    for fuel in ['Lignite', 'Hard coal', 'Natural gas', 'Nuclear']:
        w = np.zeros(n)
        for u in np.nonzero(fl.fuel.values == fuel)[0]: w[sl['P'].start + u * T: sl['P'].start + (u + 1) * T] = dur
        tech[fuel] = add(fuel, 'technology', root, w)
    w = np.zeros(n); w[sl['W']] = dur; add('Wind existing', 'technology', root, w)
    w = np.zeros(n); w[sl['V']] = dur; add('Solar existing', 'technology', root, w)
    if m['invest']:
        w = np.zeros(n); w[sl['PVN']] = dur; add('Solar new (energy)', 'technology', root, w)
        w = np.zeros(n); w[sl['WN']] = dur; add('Wind new (energy)', 'technology', root, w)
        w = np.zeros(n); w[sl['KP']] = 1.0; add('Solar new capacity [MW]', 'capacity', -1, w)
        w = np.zeros(n); w[sl['KW']] = 1.0; add('Wind new capacity [MW]', 'capacity', -1, w)
    w = np.zeros(n)
    for u in np.nonzero(fl.fuel.isin(['Lignite', 'Hard coal']).values)[0]: w[sl['P'].start + u * T: sl['P'].start + (u + 1) * T] = dur
    coal = add('Coal (lignite + hard coal)', 'aggregate', root, w)
    cls = {}
    for fuel in ['Lignite', 'Hard coal', 'Natural gas']:
        for bb in sorted(fl[fl.fuel == fuel].bin.unique()):
            w = np.zeros(n)
            for u in np.nonzero((fl.fuel.values == fuel) & (fl.bin.values == bb))[0]: w[sl['P'].start + u * T: sl['P'].start + (u + 1) * T] = dur
            cls[(fuel, bb)] = add('%s class %d' % (fuel, bb), 'class', tech[fuel], w)
    for u in range(U):
        w = np.zeros(n); w[sl['P'].start + u * T: sl['P'].start + (u + 1) * T] = dur
        par = tech['Nuclear'] if fl.fuel[u] == 'Nuclear' else cls[(fl.fuel[u], fl.bin[u])]
        add(fl.name[u], 'unit', par, w)
    return np.column_stack(cols), Hierarchy(names, levels, parent)
