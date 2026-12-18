"""
Macro tab math: the class 137A quad method (OECD GDP+ and CPI), a build-your-own-GDP mix from
FRED series, the Monte Carlo quad forecast and the top-down vs bottom-up comparison.

The forecast follows guardian_joseQUADS_USA.xlsx:
- GDP+ = average of the OECD's CLI, BCI and CCI (amplitude adjusted, about 100)
- CPI = consumer-price inflation, % over the past 12 months
- A month's quad comes from whether GDP+ and CPI went up or down from the month before
  (1 = growth up, inflation down; 2 = both up; 3 = growth down, inflation up; 4 = both down)
- Each future month = FORECAST.ETS (trend + a repeating cycle, 67 months in the class sheet)
  built on everything before it, times a random "Brownian" factor:
      CLI, BCI, CCI:  EXP(drift + (sd / 3) * NORMSINV(RAND()))
      CPI:            (EXP(drift + (sd / 6) * NORMSINV(RAND())) - 1) / 12 + 1
  where drift = average monthly log change - variance / 2 and sd = its standard deviation.
  As in the sheet, one draw per series per run is applied to every future month, and each
  month's forecast feeds the next one.
- Running that 1,000 times and counting how often each quad shows up gives the odds.

Here Excel's FORECAST.ETS is replaced by an additive Holt-Winters model (the same kind of
exponential smoothing), fitted once to the real history and then rolled forward month by month.
"""
import numpy as np
import pandas as pd

REGIMES = ["Disinflation", "Reflation", "Stagflation", "Deflation"]
CLASS_CYCLE = 67          # FORECAST.ETS.SEASONALITY on GDP+ in the class sheet
SD_DIVISOR = {"CLI": 3, "BCI": 3, "CCI": 3, "CPI": 6, "MIX": 3}
FAKE_GDP = ["PERMIT", "PAYEMS", "AMTMNO", "CSUSHPISA", "POLVOILUSDM"]   # Dr. N's mix
HISTORY_START = "1960-01-01"


# ---- Inputs ----------------------------------------------------------------------------------
def gdp_plus(oecd):
    """Average of CLI, BCI and CCI (like =AVERAGE(B:D) in the sheet)."""
    return oecd[["CLI", "BCI", "CCI"]].mean(axis=1).dropna()


def cpi_yoy(cpi):
    """CPI inflation, % change from 12 months earlier, monthly."""
    cpi = cpi.resample("MS").last()                # keeps a gap as a gap (Oct 2025 wasn't published)
    yoy = 100 * (cpi / cpi.shift(12) - 1)
    return yoy.interpolate(limit_area="inside", limit=2).dropna()


def quads_from(growth, inflation):
    """Class quad: up/down vs the month before (=IF(E3>E2,1,-1)), so a tie counts as down."""
    both = pd.DataFrame({"g": growth, "i": inflation}).dropna()
    g_up, i_up = both["g"].diff() > 0, both["i"].diff() > 0
    q = pd.Series(np.select([g_up & ~i_up, g_up & i_up, ~g_up & i_up], [1, 2, 3], 4),
                  index=both.index, dtype=float)
    return q.iloc[1:]


def to_daily(monthly, index, lag=pd.DateOffset(months=1, days=15)):
    """A monthly series counted from roughly when it's published (the next month's middle)."""
    s = monthly.copy()
    s.index = s.index + lag
    return s.reindex(s.index.union(index)).ffill().reindex(index)


# ---- Build your own GDP ------------------------------------------------------------------------
def monthly(s):
    s = s.dropna()
    return s.resample("MS").mean().ffill()


def rebase(series, start=None):
    """Each series turned into an index that starts at 1 (=1 * (1 + % change) each month),
    on the months all of them have."""
    df = pd.DataFrame({k: monthly(v) for k, v in series.items()}).dropna()
    if start is not None:
        df = df.loc[pd.Timestamp(start):]
    if df.empty:
        return df
    return (1 + df.pct_change().fillna(0)).cumprod()


def mix(rebased):
    return rebased.mean(axis=1).rename("Your GDP mix")


def yoy(s, periods):
    return 100 * (s / s.shift(periods) - 1)


# ---- Holt-Winters (additive trend and cycle) --------------------------------------------------
ALPHAS = np.append(np.round(np.arange(0.05, 1.0, 0.05), 2), 0.99)
BETAS = np.array([0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7])
GAMMAS = np.array([0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5])


def cycle_shape(y, m):
    """Average gap between the series and its centred m-month moving average at each point of
    the cycle, over the whole history (classical decomposition), centred on zero."""
    s = pd.Series(y)
    trend = s.rolling(m, center=True).mean()
    if m % 2 == 0:
        trend = trend.rolling(2).mean().shift(-1)
    gap = (s - trend).groupby(np.arange(len(s)) % m).mean()
    gap = gap.reindex(range(m)).fillna(0)
    return (gap - gap.mean()).values


def hw_fit(y, m):
    """Fit level/trend/cycle smoothing by least squares over a grid; return the end state."""
    y = np.asarray(y, float)
    n = len(y)
    m = int(m) if m and m >= 2 and n >= 3 * m else 0
    if m:
        level0 = y[:m].mean()
        trend0 = (y[m:2 * m].mean() - level0) / m
        season0 = cycle_shape(y, m)
        gam = GAMMAS
    else:
        level0, trend0, season0, gam = y[0], y[1] - y[0], None, np.array([0.0])
    a, b, g = (x.ravel() for x in np.meshgrid(ALPHAS, BETAS, gam, indexing="ij"))
    k = len(a)
    lev = np.full(k, level0)
    tr = np.full(k, trend0)
    sea = np.tile(season0, (k, 1)) if m else None
    sse = np.zeros(k)
    for t in range(n):
        s = sea[:, t % m] if m else 0.0
        e = y[t] - (lev + tr + s)
        sse += e * e
        new = a * (y[t] - s) + (1 - a) * (lev + tr)
        tr = b * (new - lev) + (1 - b) * tr
        if m:
            sea[:, t % m] = g * (y[t] - new) + (1 - g) * s
        lev = new
    i = int(np.argmin(sse))
    return dict(alpha=a[i], beta=b[i], gamma=g[i], m=m, level=lev[i], trend=tr[i],
                season=(sea[i].copy() if m else None), phase=n % m if m else 0,
                rmse=float(np.sqrt(sse[i] / n)))


def hw_roll(fit, factors, horizon):
    """Roll the fitted model forward: each month = one-step forecast * factor, and that value
    becomes history for the next month (like FORECAST.ETS over the growing table)."""
    runs = len(factors)
    a, b, g, m = fit["alpha"], fit["beta"], fit["gamma"], fit["m"]
    lev = np.full(runs, fit["level"])
    tr = np.full(runs, fit["trend"])
    sea = np.tile(fit["season"], (runs, 1)) if m else None
    out = np.empty((runs, horizon))
    for h in range(horizon):
        j = (fit["phase"] + h) % m if m else 0
        s = sea[:, j] if m else 0.0
        y = (lev + tr + s) * factors
        out[:, h] = y
        new = a * (y - s) + (1 - a) * (lev + tr)
        tr = b * (new - lev) + (1 - b) * tr
        if m:
            sea[:, j] = g * (y - new) + (1 - g) * s
        lev = new
    return out


def log_changes(s):
    """=LN(B3/B2), and for CPI =IFERROR(LN(F3/F2), previous) when inflation crosses zero."""
    ratio = s / s.shift(1)
    r = np.log(ratio.where(ratio > 0))
    return r.ffill().dropna()


def brownian_factors(s, name, runs, rng):
    r = log_changes(s)
    drift = r.mean() - r.var(ddof=0) / 2
    sd = r.std(ddof=0) / SD_DIVISOR.get(name, 3)
    z = rng.standard_normal(runs)
    f = np.exp(drift + sd * z)
    if name == "CPI":
        f = (f - 1) / 12 + 1
    return f, dict(drift=drift, sd=sd)


# ---- Monte Carlo quad forecast -----------------------------------------------------------------
def forecast_quads(growth_parts, cpi, cycle=CLASS_CYCLE, horizon=36, runs=1000, seed=7):
    """growth_parts: dict of monthly series whose average is the growth measure
    ({"CLI":..., "BCI":..., "CCI":...} for GDP+, or {"MIX": mix}). cpi: CPI inflation %.
    Returns a dict with the odds of each quad per future month and the paths."""
    rng = np.random.default_rng(seed)
    data = pd.DataFrame({**growth_parts, "CPI": cpi}).loc[HISTORY_START:].dropna()
    last = data.index[-1]
    future = pd.date_range(last + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
    paths, fits, shocks = {}, {}, {}
    for name in data.columns:
        fit = hw_fit(data[name].values, cycle)
        f, info = brownian_factors(data[name], name, runs, rng)
        paths[name] = hw_roll(fit, f, horizon)
        fits[name], shocks[name] = fit, info
    parts = [k for k in growth_parts]
    growth_hist = data[parts].mean(axis=1)
    growth_path = np.mean([paths[k] for k in parts], axis=0)            # runs x horizon
    g_prev = np.column_stack([np.full(runs, growth_hist.iloc[-1]), growth_path[:, :-1]])
    c_prev = np.column_stack([np.full(runs, data["CPI"].iloc[-1]), paths["CPI"][:, :-1]])
    g_up, i_up = growth_path > g_prev, paths["CPI"] > c_prev
    quad = np.select([g_up & ~i_up, g_up & i_up, ~g_up & i_up], [1, 2, 3], 4)
    odds = pd.DataFrame({REGIMES[q - 1]: (quad == q).mean(axis=0) for q in range(1, 5)},
                        index=future)
    modal = odds.idxmax(axis=1)
    hist_q = quads_from(growth_hist, data["CPI"])
    return dict(odds=odds, modal=modal, modal_share=odds.max(axis=1), quad_runs=quad,
                growth_path=growth_path, cpi_path=paths["CPI"], growth_hist=growth_hist,
                cpi_hist=data["CPI"], hist_quads=hist_q, fits=fits, shocks=shocks,
                last=last, future=future, runs=runs, cycle=cycle)


def sequence_summary(odds, modal):
    """Group the most likely quad into runs of consecutive months."""
    rows, start = [], 0
    labels = list(modal.values)
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            chunk = odds.iloc[start:i]
            rows.append({"From": chunk.index[0].strftime("%b %Y"),
                         "To": chunk.index[-1].strftime("%b %Y"),
                         "Months": i - start,
                         "Most likely quad": labels[start],
                         "Average odds": chunk[labels[start]].mean()})
            start = i
    return pd.DataFrame(rows)


# ---- Top-down vs bottom-up ---------------------------------------------------------------------
def agreement(top, bottom, asset=None, days=20):
    """How often a top-down quad and the stock vote agree, and what the asset did next."""
    both = pd.DataFrame({"top": top, "bottom": bottom}).dropna()
    both = both.astype(int)
    share = (both["top"] == both["bottom"]).mean()
    table = pd.crosstab(both["top"].map(lambda q: f"{q} {REGIMES[q - 1]}"),
                        both["bottom"].map(lambda q: f"{q} {REGIMES[q - 1]}"),
                        normalize="all")
    out = dict(share=share, table=table, both=both)
    if asset is not None:
        fwd = (asset.shift(-days) / asset - 1).reindex(both.index)
        risk_on_top = both["top"].isin([1, 2])
        risk_on_bot = both["bottom"].isin([1, 2])
        groups = {
            "Both say growth (quad 1 or 2)": risk_on_top & risk_on_bot,
            "Both say slowdown (quad 3 or 4)": ~risk_on_top & ~risk_on_bot,
            "Stocks say growth, economy says slowdown": ~risk_on_top & risk_on_bot,
            "Economy says growth, stocks say slowdown": risk_on_top & ~risk_on_bot,
        }
        rows = []
        for name, mask in groups.items():
            f = fwd[mask].dropna()
            rows.append({"When": name, "Days": int(mask.sum()),
                         f"Avg next {days} days": f.mean() if len(f) else np.nan,
                         "% of times it rose": (f > 0).mean() if len(f) else np.nan})
        out["forward"] = pd.DataFrame(rows)
    return out
