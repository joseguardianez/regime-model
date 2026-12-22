"""
Model Lab: the research behind the "Lab" tab of the website.

* Options-expiration calendar (monthly options, quad witching, VIX) and how stocks behave
  around those dates
* Dealer gamma (GEX) and the dark-pool index (DIX) from SqueezeMetrics
* A top-down macro quad from real GDP and CPI (FRED), lagged to when the data came out
* Version 2 of the regime model: buckets ranked by relative strength, ETF buckets, and
  buckets re-picked every January with getETF using only past data (walk-forward)
* An optimizer that picks settings on 2010-2018 and grades them on 2019 onward

Everything here is plain pandas/numpy (no Streamlit), so it can also run in Colab.
"""
import io
import itertools
import os
import re

import numpy as np
import pandas as pd
import requests
from pandas.tseries.holiday import (AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay,
                                    USMartinLutherKingJr, USMemorialDay, USPresidentsDay,
                                    USThanksgivingDay, nearest_workday, sunday_to_monday)

REGIMES = ["Disinflation", "Reflation", "Stagflation", "Deflation"]

# A common quad playbook in ETFs (growth / inflation direction in brackets)
ETF_BUCKETS = {
    "Disinflation": ["XLK", "XLY", "SMH", "IWF"],   # growth up, inflation down: tech, consumer, growth
    "Reflation":    ["XLE", "XLB", "XLI", "XLF"],   # growth up, inflation up: energy, materials, industrials, banks
    "Stagflation":  ["GLD", "XLU", "TIP", "DBC"],   # growth down, inflation up: gold, utilities, TIPS, commodities
    "Deflation":    ["TLT", "XLP", "XLV", "UUP"],   # growth down, inflation down: long bonds, staples, health care, dollar
}
BENCHMARKS = ["QQQ", "SPY"]
GEX_URL = "https://squeezemetrics.com/monitor/static/DIX.csv"
FRED_URLS = ["https://fred.stlouisfed.org/graph/fredgraph.csv?id={}",
             "https://fred.stlouisfed.org/data/{}.txt"]
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"}


# Macro quad calendar from ETF_Bucketing.xlsm: "month the quad starts:quad", in order.
# Used by the Add tickers tab to rank a stock the same way getETF does.
QUAD_RUNS = (
    "2005-01:4;2005-02:3;2005-05:4;2005-06:1;2005-07:2;2005-08:3;2005-10:1;2006-01:2;2006-02:"
    "4;2006-04:3;2006-07:4;2006-08:1;2006-11:2;2007-01:1;2007-02:3;2007-04:1;2007-05:2;2007-0"
    "6:1;2007-07:4;2007-09:3;2007-12:4;2008-01:3;2008-02:4;2008-05:3;2008-08:4;2009-02:3;2009"
    "-03:1;2009-08:2;2010-01:1;2010-03:2;2010-04:4;2010-07:3;2010-08:4;2010-09:1;2010-10:2;20"
    "10-11:1;2010-12:2;2011-03:3;2011-10:1;2012-04:4;2012-08:2;2012-11:4;2013-01:1;2013-02:2;"
    "2013-03:1;2013-05:2;2013-08:1;2013-09:4;2013-11:2;2014-01:3;2014-02:1;2014-03:2;2014-06:"
    "1;2015-01:4;2015-02:3;2015-04:4;2015-05:3;2015-09:4;2015-10:3;2016-01:2;2016-02:1;2016-0"
    "3:2;2016-05:1;2016-06:2;2016-07:4;2016-08:3;2016-09:2;2016-11:1;2016-12:2;2017-03:4;2017"
    "-06:1;2017-07:2;2017-10:1;2017-11:2;2017-12:1;2018-02:2;2018-04:3;2018-06:2;2018-07:3;20"
    "18-08:1;2018-09:4;2018-10:3;2018-11:4;2019-03:3;2019-05:4;2019-07:3;2019-08:4;2019-10:2;"
    "2020-02:4;2020-05:1;2020-06:2;2020-10:1;2020-12:2;2021-05:3;2021-07:4;2021-09:3;2022-04:"
    "4;2022-05:3;2022-07:4;2023-01:1;2023-02:4;2023-05:1;2023-07:2;2023-09:4;2023-12:2;2024-0"
    "1:1;2024-02:2;2024-04:4;2024-09:1;2024-10:2;2025-02:4;2025-05:3;2025-06:2;2025-09:3;2025"
    "-10:4;2026-01:1;2026-02:2;2026-03:4;2026-04:1;2026-05:2;2026-07:1;2026-08:2;2026-11:1;20"
    "27-01:2"
)
QUAD_START = "2005-01-03"


def quad_for_dates(index):
    """Macro quad (1-4) for each date, from the ETF_Bucketing calendar."""
    runs = [s.split(":") for s in QUAD_RUNS.split(";")]
    starts = np.array([m for m, _ in runs])
    quads = np.array([int(q) for _, q in runs])
    months = np.array(pd.DatetimeIndex(index).strftime("%Y-%m"))
    pos = np.searchsorted(starts, months, side="right") - 1
    return pd.Series(np.where(pos >= 0, quads[pos.clip(0)], 0), index=index)


def yield_pct(s):
    """Yahoo has quoted some yield indices x10 in the past; bring them back to percent."""
    return s / 10 if s.dropna().median() > 20 else s


def fill_missing(adj, tickers, start, tries=2, wait=3):
    """yfinance sometimes leaves a ticker out of a big download (for example "database is
    locked" from its cache when many tickers download at once). Download each missing one on
    its own, without threads, and add it back. Tickers Yahoo has no data for stay out."""
    import time
    import yfinance as yf
    adj = adj.copy()
    for t in tickers:
        if t in adj.columns and adj[t].notna().any():
            continue
        for attempt in range(tries):
            try:
                data = yf.download(t, start=start, auto_adjust=False, progress=False,
                                   threads=False)
                col = data["Adj Close"]
                if isinstance(col, pd.DataFrame):
                    col = col.iloc[:, 0]
                if col.notna().any():
                    adj[t] = col.reindex(adj.index)
                    print(f"Downloaded {t} again on its own", flush=True)
                    break
            except Exception as err:
                print(f"Retrying {t} failed:", err, flush=True)
            time.sleep(wait * (attempt + 1))
    return adj


def tbill_daily(irx, index):
    """Daily return of cash from the 3-month T-bill yield (^IRX)."""
    return (yield_pct(irx).reindex(index).ffill() / 100 / 252).fillna(0)

# ----------------------------------------------------------------------------------
# Options expiration calendar
# ----------------------------------------------------------------------------------
class NYSEHolidays(AbstractHolidayCalendar):
    rules = [
        Holiday("New Year's Day", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr, USPresidentsDay, GoodFriday, USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay, USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


def third_friday(year, month):
    first = pd.Timestamp(year=year, month=month, day=1)
    return first + pd.Timedelta(days=(4 - first.weekday()) % 7 + 14)


def expiration_calendar(start_year, end_year):
    """Monthly stock/index options expiration (third Friday, or the business day before it if
    that's a holiday), quad witching (the March/June/September/December ones) and VIX
    expiration (the Wednesday 30 days before the third Friday of the next month; if that
    Wednesday or that Friday is a holiday, the business day before the Wednesday)."""
    hol = set(NYSEHolidays().holidays(f"{start_year - 1}-01-01", f"{end_year + 1}-12-31"))

    def is_bd(d):
        return d.weekday() < 5 and d not in hol

    def prev_bd(d):
        d -= pd.Timedelta(days=1)
        while not is_bd(d):
            d -= pd.Timedelta(days=1)
        return d

    rows = []
    for y in range(start_year, end_year + 1):
        for m in range(1, 13):
            f = third_friday(y, m)
            rows.append({"Date": f if is_bd(f) else prev_bd(f),
                         "Event": "Quad witching" if m in (3, 6, 9, 12)
                         else "Monthly options expiration"})
            nxt = third_friday(y + (m == 12), m % 12 + 1)
            wed = nxt - pd.Timedelta(days=30)
            rows.append({"Date": wed if is_bd(wed) and is_bd(nxt) else prev_bd(wed),
                         "Event": "VIX expiration"})
    return pd.DataFrame(rows).sort_values("Date").reset_index(drop=True)


def expiration_flags(index, cal):
    """Per trading day: offset from the nearest options expiration, and flags for the week
    before/after it and VIX expiration days."""
    idx = pd.DatetimeIndex(index)
    pos = np.arange(len(idx))
    opex = cal[cal["Event"] != "VIX expiration"]
    quad = set(cal.loc[cal["Event"] == "Quad witching", "Date"])
    opex_pos = pos[idx.isin(opex["Date"])]
    out = pd.DataFrame(index=idx)
    if len(opex_pos) == 0:
        out["offset"] = np.nan
    else:
        nearest = opex_pos[np.abs(pos[:, None] - opex_pos[None, :]).argmin(axis=1)]
        out["offset"] = pos - nearest
    out["opex_week"] = out["offset"].between(-4, 0)
    out["week_after"] = out["offset"].between(1, 5)
    quad_pos = pos[idx.isin(list(quad))]
    out["quad_week"] = False
    for p in quad_pos:
        out.iloc[max(p - 4, 0):p + 1, out.columns.get_loc("quad_week")] = True
    out["vix_exp"] = idx.isin(cal.loc[cal["Event"] == "VIX expiration", "Date"])
    return out


def expiration_effects(ret, cal):
    """How an asset's daily returns behave around expirations."""
    ret = ret.dropna()
    f = expiration_flags(ret.index, cal)
    groups = {"Week of monthly expiration": f["opex_week"],
              "Week after expiration": f["week_after"],
              "Quad witching week": f["quad_week"],
              "VIX expiration day": f["vix_exp"],
              "All other days": ~(f["opex_week"] | f["week_after"] | f["vix_exp"])}
    rows = []
    for name, m in groups.items():
        r = ret[m]
        rows.append({"Days": name, "Count": int(m.sum()),
                     "Avg daily return": r.mean(), "% of days up": (r > 0).mean(),
                     "Volatility (yearly)": r.std() * np.sqrt(252)})
    by_offset = ret.groupby(f["offset"]).mean().loc[-10:10]
    return pd.DataFrame(rows), by_offset


# ----------------------------------------------------------------------------------
# Gamma (GEX) and DIX from SqueezeMetrics
# ----------------------------------------------------------------------------------
def fetch_gex():
    """Daily SPX price, DIX and GEX (dealer gamma, $ per 1% move) since May 2011."""
    r = requests.get(GEX_URL, headers=UA, timeout=30)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date").sort_index()


def gex_table(gex, asset, days=20):
    """What the asset did over the next `days` trading days, by gamma level."""
    g = gex.reindex(asset.index).ffill()
    fwd = asset.shift(-days) / asset - 1
    vol = asset.pct_change().rolling(days).std().shift(-days) * np.sqrt(252)
    df = pd.DataFrame({"gex": g, "fwd": fwd, "vol": vol}).dropna()
    if df.empty:
        return pd.DataFrame()
    df["Gamma level"] = pd.qcut(df["gex"], 5, labels=["1 Lowest", "2", "3", "4", "5 Highest"])
    rows = []
    for name, sub in list(df.groupby("Gamma level", observed=True)) + \
            [("Negative gamma (below 0)", df[df["gex"] < 0]),
             ("Positive gamma (above 0)", df[df["gex"] >= 0])]:
        if len(sub):
            rows.append({"Gamma level": str(name), "Days": len(sub),
                         "GEX range ($bn)": f"{sub['gex'].min() / 1e9:.1f} to "
                                            f"{sub['gex'].max() / 1e9:.1f}",
                         f"Avg next {days}d return": sub["fwd"].mean(),
                         "% of times up": (sub["fwd"] > 0).mean(),
                         f"Volatility next {days}d": sub["vol"].mean()})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------
# Top-down macro quad from FRED (real GDP and CPI)
# ----------------------------------------------------------------------------------
def parse_fred(text):
    """FRED data as a Series, from either the CSV download or the plain-text page."""
    rows = re.findall(r"^(\d{4}-\d{2}-\d{2})[,\s]+(-?\d+(?:\.\d+)?)\s*$", text, flags=re.M)
    s = pd.Series([float(v) for _, v in rows], index=pd.to_datetime([d for d, _ in rows]))
    return s[~s.index.duplicated()].sort_index()


def fetch_fred(series_id):
    """Download a FRED series, trying two addresses. Raises if both fail."""
    errors = []
    for url in FRED_URLS:
        try:
            r = requests.get(url.format(series_id), headers=UA, timeout=20)
            r.raise_for_status()
            s = parse_fred(r.text)
            if len(s) > 20:
                return s
            errors.append(f"{url.split('/')[3]}: no data")
        except Exception as err:
            errors.append(f"{type(err).__name__}")
    raise RuntimeError(f"FRED {series_id}: " + "; ".join(errors))


SAVED_MACRO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "macro_data.csv")


def saved_macro():
    """Saved copy of GDPC1 and CPIAUCSL from FRED (macro_data.csv in the repo), used when FRED
    can't be reached from the server."""
    df = pd.read_csv(SAVED_MACRO, parse_dates=["date"])
    return tuple(df[df["series"] == sid].set_index("date")["value"].sort_index()
                 for sid in ("GDPC1", "CPIAUCSL"))


def _asof(s, index):
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s.reindex(s.index.union(index)).ffill().reindex(index)


def macro_quads(gdp, cpi, index):
    """Quad from the direction of growth and inflation, using only what was published:
    real GDP year-over-year growth vs the quarter before (released about a month after the
    quarter ends) and CPI year-over-year inflation vs 3 months before (released about two
    weeks after the month ends). Uses today's revised GDP data, not the first release."""
    # Put both on a regular calendar first, filling single missing readings (FRED has no
    # October 2025 CPI because of the government shutdown) so "a year ago" is really 12 months
    gdp = gdp.asfreq("QS").interpolate(limit_area="inside")
    cpi = cpi.asfreq("MS").interpolate(limit_area="inside")
    g = gdp.pct_change(4, fill_method=None)
    g_up = (g.diff() > 0).where(g.diff().notna())
    g_up.index = g_up.index + pd.DateOffset(months=3) + pd.Timedelta(days=30)
    c = cpi.pct_change(12, fill_method=None)
    c_up = ((c - c.shift(3)) > 0).where((c - c.shift(3)).notna())
    c_up.index = c_up.index + pd.DateOffset(months=1) + pd.Timedelta(days=15)
    gu, cu = _asof(g_up.dropna().astype(float), index), _asof(c_up.dropna().astype(float), index)
    quad = pd.Series(np.select([(gu == 1) & (cu == 0), (gu == 1) & (cu == 1),
                                (gu == 0) & (cu == 1), (gu == 0) & (cu == 0)],
                               [1, 2, 3, 4], default=0), index=index).replace(0, np.nan)
    detail = pd.DataFrame({"GDP growth (YoY)": _asof(g.dropna(), index),
                           "CPI inflation (YoY)": _asof(c.dropna(), index),
                           "Growth speeding up": gu, "Inflation speeding up": cu,
                           "Macro quad": quad})
    return quad, detail


# ----------------------------------------------------------------------------------
# Buckets: fixed, ETF, or re-picked every year (walk-forward getETF)
# ----------------------------------------------------------------------------------
def walk_forward_buckets(prices, quad, years, k=5, lookback_years=5, min_days=500):
    """Each January, rank every candidate the getETF way (average daily return in each
    quad over the previous `lookback_years`) and keep the k most quad-specific names per
    quad (biggest gap between their best quad and their average, scaled by how much the
    name swings day to day). Only past data is used."""
    rets = prices.pct_change(fill_method=None)
    out = {}
    for y in years:
        win = rets.loc[f"{y - lookback_years}-01-01":f"{y - 1}-12-31"]
        ok = win.columns[win.notna().sum() >= min_days]
        if len(ok) == 0:
            continue
        q = quad.reindex(win.index)
        avg = win[ok].groupby(q).mean()
        avg = avg.reindex([1, 2, 3, 4]).dropna(axis=1, how="any")
        best = avg.idxmax()
        # how much better its best quad is than its average, per unit of its own daily swings,
        # so wild small caps don't win just by being volatile
        edge = (avg.max() - avg.mean()) / win[avg.columns].std()
        out[y] = {r: list(edge[best == i + 1].sort_values(ascending=False).index[:k])
                  for i, r in enumerate(REGIMES)}
    return out


def members_on(source, year):
    """Bucket members for a year. `source` is either {regime: [...]} or {year: {regime: [...]}}."""
    if set(source) <= set(REGIMES):
        return source
    years = sorted(y for y in source if y <= year)
    return source[years[-1]] if years else source[min(source)]


def bucket_matrix(values, source, index):
    """Average of each bucket's members (dates x regimes), with yearly membership if given."""
    out = pd.DataFrame(np.nan, index=index, columns=REGIMES)
    years = sorted(set(index.year))
    for y in years:
        mask = index.year == y
        mem = members_on(source, y)
        for r in REGIMES:
            cols = [t for t in mem.get(r, []) if t in values.columns]
            if cols:
                out.loc[mask, r] = values.loc[mask, cols].mean(axis=1).to_numpy()
    return out


def score_matrix(method, votes, prices, source, index, lookback=20, smooth=5):
    """votes: share of the bucket voting BUY (the original model).
    rs: bucket's `lookback`-day return minus the average of all four buckets (relative strength)."""
    if method == "votes":
        raw = bucket_matrix(votes, source, index)
    else:
        mom = prices / prices.shift(lookback) - 1
        b = bucket_matrix(mom, source, index)
        raw = b.sub(b.mean(axis=1), axis=0)
    return raw.rolling(smooth, min_periods=1).mean() if smooth > 1 else raw


# ----------------------------------------------------------------------------------
# Rotation backtest and stats
# ----------------------------------------------------------------------------------
def top_weights(score, top_n=1):
    """Equal weights on the top_n buckets each day (ties go to the earlier regime)."""
    s = score.to_numpy(dtype=float)
    valid = ~np.isnan(s).all(axis=1)
    filled = np.where(np.isnan(s), -np.inf, s)
    order = np.argsort(-filled, axis=1, kind="stable")[:, :top_n]
    w = np.zeros_like(s)
    w[np.arange(len(s))[:, None], order] = 1.0 / top_n
    w[~valid] = np.nan
    return pd.DataFrame(w, index=score.index, columns=score.columns)


def rotation_returns(weights, bucket_ret, cash_ret, exposure=None, delay=1, cost=0.0005):
    """Daily returns of holding the chosen buckets (decided at a close, traded `delay` days
    later). exposure (0 to 1) scales how much is invested; the rest earns cash."""
    W = weights.shift(delay)
    gross = (W * bucket_ret.fillna(0)).sum(axis=1, min_count=1)
    e = pd.Series(1.0, index=W.index) if exposure is None else \
        exposure.reindex(W.index).shift(delay).fillna(1.0)
    turnover = (W.diff().abs().sum(axis=1) * e + e.diff().abs()).fillna(0)
    ret = e * gross + (1 - e) * cash_ret.reindex(W.index).fillna(0) - turnover * cost
    return ret.where(W.notna().any(axis=1))


def stats(ret, cash_ret):
    ret = ret.dropna()
    if len(ret) < 60:
        return {"Per year": np.nan, "Sharpe": np.nan, "Worst drop": np.nan, "Volatility": np.nan}
    years = len(ret) / 252
    growth = (1 + ret).cumprod()
    sd = ret.std()
    ex = ret - cash_ret.reindex(ret.index).fillna(0)
    return {"Per year": growth.iloc[-1] ** (1 / years) - 1,
            "Sharpe": ex.mean() / sd * np.sqrt(252) if sd > 0 else np.nan,
            "Worst drop": (growth / growth.cummax() - 1).min(),
            "Volatility": sd * np.sqrt(252)}


def spearman(a, b):
    m = a.notna() & b.notna()
    return a[m].rank().corr(b[m].rank()) if m.sum() > 2 else np.nan


# ----------------------------------------------------------------------------------
# Optimizer
# ----------------------------------------------------------------------------------
OVERLAYS = {
    "Gamma cut": "Half invested when dealer gamma (GEX) was negative the day before",
    "Expiration cut": "Half invested in the week after monthly options expiration",
    "Macro check": "Half invested when the GDP/CPI quad isn't one of the buckets held",
    "Vol target": "Invest less when the holdings have been swinging more than 15% a year "
                  "(past 20 days), never more than 100%",
    "Skew cut": "Half invested when the CBOE SKEW index (price of crash protection) is in the "
                "top 20% of its past year",
    "Stress cut": "Half invested when 9-day VIX is above 30-day VIX (5-day average): "
                  "short-term options priced for trouble",
    "Fear buy": "Fully invested whenever VIX is above VIX3M (5-day average), overriding cuts",
    "Correlation cut": "Half invested when Cboe's 1-month implied correlation (COR1M) is "
                       "spiking: its class Z-score 10'd is above 5",
}
COR_SPIKE = 5.0
VOL_TARGET = 0.15
OVERLAY_NEEDS = {"Gamma cut": "gex", "Expiration cut": "week_after", "Macro check": "macro",
                 "Vol target": None, "Skew cut": "skew", "Stress cut": "vix9d_ratio",
                 "Fear buy": "vix_ratio", "Correlation cut": "cor1m_z"}


def past_year_rank(s, days=252):
    """Where today's value sits within the past year (0 = lowest, 1 = highest), using only
    data up to today."""
    return s.rolling(days, min_periods=days // 2).rank(pct=True)


def exposure_series(index, weights, on, extras, bucket_ret=None):
    """How much to have invested each day (0 to 1), decided at that day's close."""
    e = pd.Series(1.0, index=index)
    if "Gamma cut" in on and extras.get("gex") is not None:
        g = extras["gex"].reindex(index).ffill().shift(1)
        e = e.where(~(g < 0), e * 0.5)
    if "Expiration cut" in on and extras.get("week_after") is not None:
        wa = extras["week_after"].reindex(index).fillna(False).astype(bool).shift(-1)
        e = e.where(~wa.fillna(False).astype(bool), e * 0.5)
    if "Macro check" in on and extras.get("macro") is not None:
        q = extras["macro"].reindex(index).to_numpy(dtype=float)
        w = weights.reindex(index).to_numpy(dtype=float)
        has_q = ~np.isnan(q) & ~np.isnan(w).all(axis=1)
        held = np.zeros(len(index), dtype=bool)
        rows = np.flatnonzero(has_q)
        held[rows] = w[rows, q[rows].astype(int) - 1] > 0
        e = e.where(~pd.Series(has_q & ~held, index=index), e * 0.5)
    if "Vol target" in on and bucket_ret is not None:
        held = (weights.reindex(index).shift(1) * bucket_ret.reindex(index).fillna(0))
        vol = held.sum(axis=1, min_count=1).rolling(20).std() * np.sqrt(252)
        e = e * (VOL_TARGET / vol).clip(upper=1).fillna(1)
    if "Skew cut" in on and extras.get("skew") is not None:
        hi = past_year_rank(extras["skew"].reindex(index).ffill()) > 0.8
        e = e.where(~hi, e * 0.5)
    if "Stress cut" in on and extras.get("vix9d_ratio") is not None:
        st_ = extras["vix9d_ratio"].reindex(index).rolling(5).mean() > 1
        e = e.where(~st_, e * 0.5)
    if "Correlation cut" in on and extras.get("cor1m_z") is not None:
        spike = extras["cor1m_z"].reindex(index).ffill(limit=3) > COR_SPIKE
        e = e.where(~spike, e * 0.5)
    if "Fear buy" in on and extras.get("vix_ratio") is not None:
        fear = extras["vix_ratio"].reindex(index).rolling(5).mean() > 1
        e = e.where(~fear, 1.0)
    return e


HINDSIGHT_SOURCE = "Your 20 stocks"


def run_optimizer(prices, votes, quad, own_buckets, cash_ret, extras, start="2010-01-01",
                  train_end="2018-12-31", delay=1, cost=0.0005, seed=0, allow_hindsight=False):
    """Stage 1: try every core setup (bucket source x scoring x settings x how many buckets)
    and rank them on 2010-2018 only. Stage 2: add every combination of the extra filters to
    the best one, again judged on 2010-2018 only. Then report 2019-onward results, which the
    optimizer never saw. Unless allow_hindsight, the winner can't come from your 20 stocks,
    because they were picked with data that includes the test years."""
    index = prices.loc[start:].index
    full_index = prices.index
    last_year = index[-1].year
    candidates = sorted(set(t for v in own_buckets.values() for t in v) |
                        set(t for v in ETF_BUCKETS.values() for t in v))
    candidates = [t for t in candidates if t in prices.columns]
    wf = walk_forward_buckets(prices[candidates], quad, range(int(start[:4]), last_year + 1))
    sources = {"Your 20 stocks": own_buckets, "Sector ETFs": ETF_BUCKETS,
               "Walk-forward picks": wf}
    rets_all = prices.pct_change(fill_method=None)
    bucket_rets = {n: bucket_matrix(rets_all, s, full_index) for n, s in sources.items()}
    cash = cash_ret.reindex(full_index).fillna(0)
    train = slice(start, train_end)
    test_start = (pd.Timestamp(train_end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    test = slice(test_start, None)

    # macro quad as a "score": 1 for the macro quad's bucket
    macro = extras.get("macro")
    rows, series = [], {}
    configs = []
    for src in sources:
        for top_n in (1, 2):
            for smooth in (1, 5, 10, 20):
                configs.append((src, "votes", 0, smooth, top_n))
                for lb in (10, 20, 40, 60):
                    configs.append((src, "rs", lb, smooth, top_n))
        if macro is not None:
            configs.append((src, "macro", 0, 1, 1))
    mom_cache = {}
    for src, method, lb, smooth, top_n in configs:
        if method == "macro":
            m = macro.reindex(full_index)
            score = pd.DataFrame({r: (m == i + 1).astype(float).where(m.notna())
                                  for i, r in enumerate(REGIMES)}, index=full_index)
        else:
            key = (src, method, lb)
            if key not in mom_cache:
                mom_cache[key] = score_matrix(method, votes, prices, sources[src], full_index,
                                              lb, 1)
            raw = mom_cache[key]
            score = raw.rolling(smooth, min_periods=1).mean() if smooth > 1 else raw
        w = top_weights(score, top_n)
        r = rotation_returns(w, bucket_rets[src], cash, None, delay, cost).loc[start:]
        tr, te = stats(r.loc[train], cash), stats(r.loc[test], cash)
        name = (f"{src} · " + {"votes": "BUY/SELL votes", "rs": f"relative strength {lb}d",
                               "macro": "GDP/CPI quad"}[method]
                + (f" · smooth {smooth}d" if method != "macro" else "") + f" · top {top_n}")
        rows.append({"Setup": name, "Source": src, "Method": method, "Lookback": lb,
                     "Smoothing": smooth, "Buckets held": top_n,
                     "Train Sharpe": tr["Sharpe"], "Train per year": tr["Per year"],
                     "Test Sharpe": te["Sharpe"], "Test per year": te["Per year"],
                     "Test worst drop": te["Worst drop"]})
        series[name] = (w, r)
    core = pd.DataFrame(rows).sort_values("Train Sharpe", ascending=False).reset_index(drop=True)
    rho = spearman(core["Train Sharpe"], core["Test Sharpe"])
    eligible = core if allow_hindsight else core[core["Source"] != HINDSIGHT_SOURCE]
    best = eligible.iloc[0]
    w_best, _ = series[best["Setup"]]
    src_best = best["Source"]

    # Stage 2: extra filters
    available = [o for o in OVERLAYS
                 if OVERLAY_NEEDS[o] is None or extras.get(OVERLAY_NEEDS[o]) is not None]
    orows, oser = [], {}
    for k in range(0, len(available) + 1):
        for combo in itertools.combinations(available, k):
            e = exposure_series(full_index, w_best, set(combo), extras, bucket_rets[src_best])
            r = rotation_returns(w_best, bucket_rets[src_best], cash, e, delay, cost).loc[start:]
            tr, te = stats(r.loc[train], cash), stats(r.loc[test], cash)
            label = " + ".join(combo) if combo else "None"
            orows.append({"Extra filters": label, "Train Sharpe": tr["Sharpe"],
                          "Train per year": tr["Per year"], "Test Sharpe": te["Sharpe"],
                          "Test per year": te["Per year"], "Test worst drop": te["Worst drop"],
                          "Average invested": e.loc[start:].mean()})
            oser[label] = (e, r)
    over = pd.DataFrame(orows).sort_values("Train Sharpe", ascending=False).reset_index(drop=True)
    pick = over.iloc[0]
    e_pick, r_pick = oser[pick["Extra filters"]]

    # Benchmarks over the same dates
    bench = {}
    for b in BENCHMARKS:
        if b in prices.columns:
            bench[f"Buy & hold {b}"] = rets_all[b].loc[start:]
    bench[f"All 4 buckets equally ({src_best})"] = bucket_rets[src_best].mean(axis=1).loc[start:]
    final_name = f"Optimized: {best['Setup']}" + \
        (f" + {pick['Extra filters']}" if pick["Extra filters"] != "None" else "")
    curves = pd.DataFrame({final_name: r_pick, **bench}).loc[start:]
    summary = []
    for col in curves:
        tr, te = stats(curves[col].loc[train], cash), stats(curves[col].loc[test], cash)
        summary.append({"Strategy": col, "2010-2018 per year": tr["Per year"],
                        "2010-2018 Sharpe": tr["Sharpe"], "2019+ per year": te["Per year"],
                        "2019+ Sharpe": te["Sharpe"], "2019+ worst drop": te["Worst drop"]})

    # The simple portfolio: all four buckets equally, with and without each filter
    simple = []
    for src_name in ("Walk-forward picks", "Sector ETFs"):
        w_eq = pd.DataFrame(0.25, index=full_index, columns=REGIMES)
        for label, on in (("None", set()), ("Gamma cut", {"Gamma cut"}),
                          ("Vol target", {"Vol target"}),
                          ("Gamma cut + Vol target", {"Gamma cut", "Vol target"})):
            if any(OVERLAY_NEEDS[o] and extras.get(OVERLAY_NEEDS[o]) is None for o in on):
                continue
            e = exposure_series(full_index, w_eq, on, extras, bucket_rets[src_name])
            r = rotation_returns(w_eq, bucket_rets[src_name], cash, e, delay, cost).loc[start:]
            tr, te = stats(r.loc[train], cash), stats(r.loc[test], cash)
            simple.append({"Portfolio": f"All 4 buckets equally ({src_name})",
                           "Extra filters": label, "2010-2018 per year": tr["Per year"],
                           "2010-2018 Sharpe": tr["Sharpe"], "2019+ per year": te["Per year"],
                           "2019+ Sharpe": te["Sharpe"], "2019+ worst drop": te["Worst drop"],
                           "Average invested": e.loc[start:].mean()})
    simple = pd.DataFrame(simple)

    # How each bucket source did overall, against buy & hold QQQ on the unseen years
    qqq_test = stats(rets_all["QQQ"].loc[test], cash)["Sharpe"] if "QQQ" in prices else np.nan
    by_source = []
    for src_name, grp in core.groupby("Source", sort=False):
        by_source.append({"Bucket source": src_name + (" (picked with hindsight)"
                                                       if src_name == HINDSIGHT_SOURCE else ""),
                          "Versions": len(grp),
                          "Median 2010-2018 Sharpe": grp["Train Sharpe"].median(),
                          "Median 2019+ Sharpe": grp["Test Sharpe"].median(),
                          "Best 2019+ Sharpe": grp["Test Sharpe"].max(),
                          "Beat QQQ's 2019+ Sharpe": (grp["Test Sharpe"] > qqq_test).mean()})
    by_source = pd.DataFrame(by_source)

    # Luck test on the unseen years: same picks, shifted to random dates
    rng = np.random.default_rng(seed)
    wt = w_best.loc[test_start:].dropna(how="all")
    br, ct = bucket_rets[src_best].loc[wt.index], cash.loc[wt.index]
    et = e_pick.reindex(wt.index)
    real = stats(rotation_returns(wt, br, ct, et, delay, cost), ct)["Sharpe"]
    sims = []
    vals = wt.to_numpy()
    for k in rng.integers(126, max(127, len(vals) - 126), 500):
        ws = pd.DataFrame(np.roll(vals, k, axis=0), index=wt.index, columns=wt.columns)
        sims.append(stats(rotation_returns(ws, br, ct, et, delay, cost), ct)["Sharpe"])
    sims = np.array(sims, dtype=float)
    luck = {"real": real, "avg_random": np.nanmean(sims), "share_as_good": float(np.mean(sims >= real))}

    # Today's pick
    last_w = w_best.dropna(how="all").iloc[-1]
    held = [r for r in REGIMES if last_w[r] > 0]
    mem = members_on(sources[src_best], full_index[-1].year)
    today = {"date": w_best.dropna(how="all").index[-1], "buckets": held,
             "names": {r: mem.get(r, []) for r in held},
             "exposure": float(e_pick.dropna().iloc[-1]), "setup": final_name}
    return {"core": core, "rho": rho, "overlays": over, "summary": pd.DataFrame(summary),
            "curves": curves, "test_start": test_start, "luck": luck, "today": today,
            "walk_forward": wf, "best_source": src_best, "by_source": by_source,
            "qqq_test_sharpe": qqq_test, "simple": simple}


# ----------------------------------------------------------------------------------
# Paper-trading tracker: rules locked on Nov 30, 2026, results only from after that close
# ----------------------------------------------------------------------------------
TRACK_START = "2026-11-30"
TRACKED = {
    "Four buckets, equal weight": "All 4 walk-forward buckets at 25% each",
    "Four buckets + gamma cut": "Same, but half in cash the day after dealer gamma is negative",
    "Four buckets + vol target": "Same, but invest less when it has been swinging more than 15% "
                                 "a year",
    "Lab's optimized pick": "Walk-forward picks, relative strength 60d, smooth 10d, top 2 "
                            "buckets + Macro check + Fear buy",
}


def candidates_for(own_buckets, prices):
    names = sorted(set(t for v in own_buckets.values() for t in v) |
                   set(t for v in ETF_BUCKETS.values() for t in v))
    return [t for t in names if t in prices.columns]


def paper_tracker(prices, quad, own_buckets, cash_ret, extras, start=TRACK_START, cost=0.0005):
    """Growth of $10,000 for each tracked portfolio from the close of `start`, plus what each
    one holds now. The rules never change after `start`, so this is a true out-of-sample test."""
    index = prices.index
    wf = walk_forward_buckets(prices[candidates_for(own_buckets, prices)], quad,
                              range(2010, index[-1].year + 1))
    rets = prices.pct_change(fill_method=None)
    br = bucket_matrix(rets, wf, index)
    cash = cash_ret.reindex(index).fillna(0)
    w_eq = pd.DataFrame(0.25, index=index, columns=REGIMES)
    score = score_matrix("rs", None, prices, wf, index, 60, 10)
    w_opt = top_weights(score, 2)
    plans = {"Four buckets, equal weight": (w_eq, set()),
             "Four buckets + gamma cut": (w_eq, {"Gamma cut"}),
             "Four buckets + vol target": (w_eq, {"Vol target"}),
             "Lab's optimized pick": (w_opt, {"Macro check", "Fear buy"})}
    daily, holdings = {}, {}
    mem = members_on(wf, index[-1].year)
    for name, (w, on) in plans.items():
        e = exposure_series(index, w, on, extras, br)
        daily[name] = rotation_returns(w, br, cash, e, 1, cost)
        last_w = w.dropna(how="all").iloc[-1]
        holdings[name] = {"buckets": {r: mem.get(r, []) for r in REGIMES if last_w[r] > 0},
                          "invested": float(e.dropna().iloc[-1])}
    for b in BENCHMARKS:
        if b in prices.columns:
            daily[f"Buy & hold {b}"] = rets[b]
    daily = pd.DataFrame(daily).loc[start:].fillna(0)
    if len(daily) and daily.index[0] == pd.Timestamp(start):
        daily.iloc[0] = 0.0                       # we start at the close of `start`
    nav = 10000 * (1 + daily).cumprod()
    return nav, holdings, wf


# ----------------------------------------------------------------------------------
# Machine-learning version (walk-forward: retrained every January on past data only)
# ----------------------------------------------------------------------------------
ML_FEATURES = ["rs10", "rs20", "rs60", "vol20", "votes", "votes19", "vix_ratio", "gex",
               "vix9d_ratio", "skew_rank", "vvix",
               "macro_1", "macro_2", "macro_3", "macro_4", "bucket_1", "bucket_2",
               "bucket_3", "bucket_4"]


def ml_panel(prices, votes, source, index, extras, horizon=21):
    """One row per (day, bucket): what was known that day, and how the bucket did over the
    next `horizon` trading days compared with the other three (the thing to predict)."""
    rets = prices.pct_change(fill_method=None)
    br = bucket_matrix(rets, source, index)
    per_bucket = {}
    for lb in (10, 20, 60):
        b = bucket_matrix(prices / prices.shift(lb) - 1, source, index)
        per_bucket[f"rs{lb}"] = b.sub(b.mean(axis=1), axis=0)
    per_bucket["vol20"] = br.rolling(20).std() * np.sqrt(252)
    v = bucket_matrix(votes, source, index)
    per_bucket["votes"], per_bucket["votes19"] = v, v.rolling(19).mean()
    fwd = np.log1p(br.fillna(0)).rolling(horizon).sum().shift(-horizon)
    fwd = fwd.where(br.notna().rolling(horizon).sum().shift(-horizon) >= horizon * 0.8)
    per_bucket["target"] = fwd.sub(fwd.mean(axis=1), axis=0)
    market = pd.DataFrame(index=index)
    market["vix_ratio"] = (extras["vix_ratio"].reindex(index).rolling(5).mean()
                           if extras.get("vix_ratio") is not None else np.nan)
    market["gex"] = (extras["gex"].reindex(index).ffill().shift(1) / 1e9
                     if extras.get("gex") is not None else np.nan)
    market["vix9d_ratio"] = (extras["vix9d_ratio"].reindex(index).rolling(5).mean()
                             if extras.get("vix9d_ratio") is not None else np.nan)
    market["skew_rank"] = (past_year_rank(extras["skew"].reindex(index).ffill())
                           if extras.get("skew") is not None else np.nan)
    market["vvix"] = (extras["vvix"].reindex(index).ffill() / 100
                      if extras.get("vvix") is not None else np.nan)
    mq = extras["macro"].reindex(index) if extras.get("macro") is not None else \
        pd.Series(np.nan, index=index)
    for q in (1, 2, 3, 4):
        market[f"macro_{q}"] = (mq == q).astype(float).where(mq.notna())
    rows = []
    for i, r in enumerate(REGIMES):
        df = pd.DataFrame({k: per_bucket[k][r] for k in per_bucket}, index=index)
        df = df.join(market)
        for j in range(4):
            df[f"bucket_{j + 1}"] = float(i == j)
        df["date"], df["bucket"] = index, r
        rows.append(df)
    return pd.concat(rows, ignore_index=True), br


def run_ml(prices, votes, quad, own_buckets, cash_ret, extras, first_year=2013,
           horizon=21, top_n=2, smooth=5, delay=1, cost=0.0005, train_end="2018-12-31",
           seed=0):
    """For each bucket source, train a gradient-boosting model every January on all earlier
    years (leaving a one-month gap so no answer leaks in), predict that year, and hold the
    top_n buckets it likes best. Every prediction is out of sample."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    index = prices.index
    wf = walk_forward_buckets(prices[candidates_for(own_buckets, prices)], quad,
                              range(2010, index[-1].year + 1))
    sources = {"Walk-forward picks": (wf, "2010-01-01"), "Sector ETFs": (ETF_BUCKETS, "2006-01-01")}
    cash = cash_ret.reindex(index).fillna(0)
    start = f"{first_year}-01-01"
    test_start = (pd.Timestamp(train_end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    results, curves, ic_rows, picks, luck = [], {}, [], {}, {}
    for src, (source, data_from) in sources.items():
        panel, br = ml_panel(prices, votes, source, index, extras, horizon)
        panel = panel[panel["date"] >= data_from]
        preds = pd.DataFrame(np.nan, index=index, columns=REGIMES)
        for y in range(first_year, index[-1].year + 1):
            cut = index.searchsorted(pd.Timestamp(f"{y}-01-01"))
            if cut <= horizon:
                continue
            last_train_day = index[cut - horizon]
            tr = panel[(panel["date"] < last_train_day) & panel["target"].notna()]
            te = panel[panel["date"].dt.year == y]
            if len(tr) < 2000 or te.empty:
                continue
            model = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05,
                                                  max_leaf_nodes=15, min_samples_leaf=200,
                                                  l2_regularization=1.0, random_state=seed)
            model.fit(tr[ML_FEATURES], tr["target"])
            te = te.assign(pred=model.predict(te[ML_FEATURES]))
            wide = te.pivot(index="date", columns="bucket", values="pred")
            preds.loc[wide.index, wide.columns] = wide.to_numpy()
            # how well the predictions lined up with what actually happened (per day, across buckets)
            real = te.pivot(index="date", columns="bucket", values="target")
            ic = wide.T.corrwith(real.T).dropna() if len(real.dropna()) else pd.Series(dtype=float)
            ic_rows.append({"Source": src, "Year": y, "Avg daily correlation": ic.mean()})
        score = preds.rolling(smooth, min_periods=1).mean()
        w = top_weights(score, top_n)
        r = rotation_returns(w, br, cash, None, delay, cost).loc[start:]
        curves[f"ML picks ({src})"] = r
        curves[f"All 4 buckets equally ({src})"] = br.mean(axis=1).loc[start:]
        last = w.dropna(how="all")
        if len(last):
            held = [rg for rg in REGIMES if last.iloc[-1][rg] > 0]
            mem = members_on(source, index[-1].year)
            picks[src] = {"date": last.index[-1], "buckets": {rg: mem.get(rg, []) for rg in held}}
        # luck test on 2019+: same picks moved to random dates
        wt = w.loc[test_start:].dropna(how="all")
        if len(wt) > 300:
            brt, ct = br.loc[wt.index], cash.loc[wt.index]
            real_s = stats(rotation_returns(wt, brt, ct, None, delay, cost), ct)["Sharpe"]
            rng, vals, sims = np.random.default_rng(seed), wt.to_numpy(), []
            for k in rng.integers(126, len(vals) - 126, 300):
                ws = pd.DataFrame(np.roll(vals, k, axis=0), index=wt.index, columns=wt.columns)
                sims.append(stats(rotation_returns(ws, brt, ct, None, delay, cost), ct)["Sharpe"])
            sims = np.array(sims, dtype=float)
            luck[src] = {"real": real_s, "avg_random": np.nanmean(sims),
                         "share_as_good": float(np.mean(sims >= real_s))}
    for b in BENCHMARKS:
        if b in prices.columns:
            curves[f"Buy & hold {b}"] = prices[b].pct_change(fill_method=None).loc[start:]
    curves = pd.DataFrame(curves)
    for col in curves:
        a, b_ = stats(curves[col].loc[start:train_end], cash), stats(curves[col].loc[test_start:], cash)
        results.append({"Strategy": col, f"{first_year}-2018 per year": a["Per year"],
                        f"{first_year}-2018 Sharpe": a["Sharpe"], "2019+ per year": b_["Per year"],
                        "2019+ Sharpe": b_["Sharpe"], "2019+ worst drop": b_["Worst drop"]})
    return {"summary": pd.DataFrame(results), "curves": curves, "ic": pd.DataFrame(ic_rows),
            "picks": picks, "luck": luck, "test_start": test_start, "first_year": first_year}

