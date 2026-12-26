"""Loading data for the website: prices (from the file the daily job saves, or Yahoo
Finance), the Lab's inputs and runs, and the ticker ranking. Results are cached so
the site stays fast."""
import os

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

import cboe
import data_sources as ds
import lab
import price_cache
import site_cache
from app_calc import build_regimes, compute_signal, lead_lag, quad_for_dates, stock_vote
from app_settings import DEFAULT_START, QUAD_START, REGIMES, SIGNALS


# ----------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------
@st.cache_data(ttl=6 * 60 * 60, show_spinner="Downloading prices from Yahoo Finance...")
def load_prices(tickers, start):
    """Adj Close for every ticker, plus the VIX close. Cached for 6 hours. Uses the saved
    prices (price_cache.py) when they have every ticker, otherwise Yahoo."""
    part, miss = site_cache.split(list(tickers) + ["^VIX"], start)
    if not miss:
        adj = part.drop(columns="^VIX").dropna(how="all")
        return adj, part["^VIX"].reindex(adj.index).ffill()
    data = yf.download(list(tickers) + ["^VIX"], start=start, auto_adjust=False, progress=False)
    adj = data["Adj Close"].drop(columns="^VIX", errors="ignore")
    vix = data["Close"]["^VIX"]
    adj = adj.dropna(how="all")                      # keep stock-market days only
    vix = vix.reindex(adj.index).ffill()
    return adj, vix


@st.cache_data(ttl=6 * 60 * 60, show_spinner="Downloading prices from Yahoo Finance...")
def load_asset(ticker, start):
    """Adj Close for one comparison ticker: any Yahoo symbol, such as a stock, an ETF,
    an index (^GSPC) or crypto (BTC-USD). Empty if Yahoo has nothing for it."""
    part, miss = site_cache.split([ticker], start)
    if not miss:
        return part[ticker].dropna().rename(ticker)
    for symbol in dict.fromkeys([ticker, ticker.replace(".", "-")]):   # BRK.B -> BRK-B
        data = yf.download(symbol, start=start, auto_adjust=False, progress=False)
        if data is None or data.empty:
            continue
        col = "Adj Close" if "Adj Close" in data.columns.get_level_values(0) else "Close"
        s = data[col]
        s = (s.iloc[:, 0] if isinstance(s, pd.DataFrame) else s).dropna()
        if len(s):
            return s.rename(ticker)
    return pd.Series(dtype=float, name=ticker)


@st.cache_data(ttl=6 * 60 * 60, show_spinner=False)
def regimes(prices, vix, bucket_items, smooth_days):
    """build_regimes, cached: every click on the page reruns it, and the answer only changes
    when the prices, buckets or smoothing do. bucket_items: ((regime, (tickers...)), ...)."""
    return build_regimes(prices, vix, {r: list(t) for r, t in bucket_items}, smooth_days)


@st.cache_data(ttl=6 * 60 * 60, show_spinner=False, max_entries=500)
def cached_lead_lag(risk_on, asset, window=20, max_shift=30):
    """app_calc.lead_lag, cached: the Signals tab runs it about 20 times on every click."""
    return lead_lag(risk_on, asset, window, max_shift)


@st.cache_data(ttl=6 * 60 * 60, show_spinner="Downloading warning-signal data...")
def load_signal_prices(tickers, start):
    """Closing prices for the warning-signal tickers. Cached for 6 hours."""
    part, miss = site_cache.split(tickers, start)
    if not miss:
        return part.dropna(how="all")
    data = yf.download(list(tickers), start=start, auto_adjust=False, progress=False)
    return data["Adj Close"].dropna(how="all")


def signal_flags(names, lookback, index, start):
    """Warning flags for the chosen signals (same rules as the Warning signals tab), on the
    trading days in `index`, from `start`."""
    tickers = sorted({t for n in names for t in SIGNALS[n]["tickers"]})
    if not tickers:
        return {}
    px = load_signal_prices(tuple(tickers), str(start)).reindex(index).ffill()
    out = {}
    for n in names:
        result = compute_signal(SIGNALS[n], px, lookback)
        if result is not None:
            out[n] = result
    return out


# ----------------------------------------------------------------------------------
# Lab: expirations, gamma, macro quad, model v2 and the optimizer (research in lab.py)
# ----------------------------------------------------------------------------------
@st.cache_data(ttl=6 * 60 * 60, show_spinner=False)
def load_gex():
    return lab.fetch_gex()


@st.cache_data(ttl=24 * 60 * 60, show_spinner=False)
def load_macro_inputs():
    """GDP and CPI: the copy the daily job saves every evening (macro_data.csv), or FRED if
    that copy is missing or older than the release schedule allows. FRED often doesn't
    answer cloud servers, and waiting for it made the Macro tab take ~40 seconds to open.
    Returns (gdp, cpi, note)."""
    try:
        gdp, cpi = lab.saved_macro()
        today = pd.Timestamp.today()
        # CPI comes out monthly about 2 weeks after the month; GDP quarterly, a month after
        if (today - cpi.index[-1]).days <= 80 and (today - gdp.index[-1]).days <= 220:
            return gdp, cpi, (f"GDP and CPI as saved by the daily job (CPI through "
                              f"{cpi.index[-1]:%b %Y}, GDP through "
                              f"Q{(gdp.index[-1].month - 1) // 3 + 1} {gdp.index[-1].year}).")
    except Exception:
        pass
    try:
        return lab.fetch_fred("GDPC1"), lab.fetch_fred("CPIAUCSL"), ""
    except Exception as err:
        gdp, cpi = lab.saved_macro()
        return gdp, cpi, (f"FRED didn't respond ({err}), so this uses the saved copy in the "
                          f"repo (CPI through {cpi.index[-1]:%b %Y}, GDP through "
                          f"Q{(gdp.index[-1].month - 1) // 3 + 1} {gdp.index[-1].year}).")


@st.cache_data(ttl=6 * 60 * 60, show_spinner="Downloading prices since 2005 for the Lab...")
def load_lab_prices(tickers):
    part, miss = site_cache.split(list(tickers) + price_cache.VOL_TICKERS, price_cache.START)
    if not miss:
        return part
    data = yf.download(list(tickers) + ["^VIX", "^VIX3M", "^IRX", "^VIX9D", "^VVIX", "^SKEW"],
                       start="2005-01-01",
                       auto_adjust=False, progress=False)
    return data["Adj Close"]


def lab_inputs(own_items):
    """Prices since 2005, BUY/SELL votes, quads, cash and the extra data, for the optimizer
    and the machine-learning model."""
    own = {r: list(t) for r, t in own_items}
    tickers = sorted(set(t for v in own.values() for t in v) |
                     set(t for v in lab.ETF_BUCKETS.values() for t in v) | set(lab.BENCHMARKS))
    px = load_lab_prices(tuple(tickers))
    prices = px[[t for t in tickers if t in px and px[t].notna().any()]].dropna(how="all")
    vix = px["^VIX"].reindex(prices.index).ffill()
    votes = pd.DataFrame({t: stock_vote(prices[t], vix) for t in prices})
    quad = quad_for_dates(prices.index)
    cash = lab.tbill_daily(px["^IRX"], prices.index)
    cal = lab.expiration_calendar(2005, prices.index[-1].year + 1)
    extras = {"week_after": lab.expiration_flags(prices.index, cal)["week_after"],
              "vix_ratio": vix / px["^VIX3M"].reindex(prices.index).ffill()}
    # Free daily stand-ins for the volatility surface: short-term vs 30-day VIX, the
    # volatility of VIX (VVIX) and the CBOE SKEW index (price of crash protection)
    for name, col in (("vix9d_ratio", "^VIX9D"), ("vvix", "^VVIX"), ("skew", "^SKEW")):
        if col in px and px[col].notna().sum() > 250:
            extras[name] = (px[col].reindex(prices.index).ffill() / vix if name == "vix9d_ratio"
                            else px[col].reindex(prices.index).ffill())
    notes = []
    try:
        extras["gex"] = load_gex()["gex"]
    except Exception:
        notes.append("gamma (SqueezeMetrics didn't respond)")
    try:
        gdp, cpi, _ = load_macro_inputs()
        extras["macro"], _ = lab.macro_quads(gdp, cpi, prices.index)
    except Exception:
        notes.append("the GDP/CPI quad (no GDP/CPI data)")
    cb = ds.load_cboe()
    if "COR1M" in cb and cb["COR1M"].notna().sum() > 250:
        z = cboe.z_10d(cb["COR1M"])
        extras["cor1m_z"] = z.reindex(z.index.union(prices.index)).ffill(limit=3).reindex(prices.index)
    else:
        notes.append("the correlation cut (no Cboe data)")
    return prices, votes, quad, own, cash, extras, notes


@st.cache_data(ttl=6 * 60 * 60, show_spinner="Running the optimizer: about a minute the first "
                                              "time, instant after that...")
def run_lab(own_items, allow_hindsight=False):
    """Everything the optimizer needs, from 2005 on, then lab.run_optimizer."""
    prices, votes, quad, own, cash, extras, notes = lab_inputs(own_items)
    result = lab.run_optimizer(prices, votes, quad, own, cash, extras,
                               allow_hindsight=allow_hindsight)
    result["missing"] = notes
    return result


@st.cache_data(ttl=6 * 60 * 60, show_spinner="Training the machine-learning model year by "
                                              "year: about a minute the first time...")
def run_ml_lab(own_items):
    prices, votes, quad, own, cash, extras, notes = lab_inputs(own_items)
    result = lab.run_ml(prices, votes, quad, own, cash, extras)
    result["missing"] = notes
    return result


def read_repo_file(name):
    """A file the daily GitHub job writes into the repo (None if it isn't there yet)."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), name)
    return path if os.path.exists(path) else None


@st.cache_data(ttl=24 * 60 * 60, show_spinner="Ranking tickers by quad (getETF method)...")
def rank_tickers(tickers):
    """Average daily return in each macro quad since 2005 (or the listing date), like the
    getETF / PerformanceRank macro. Returns one row per ticker."""
    data = yf.download(list(tickers), start=QUAD_START, auto_adjust=False, progress=False)
    close = data["Close"] if isinstance(data.columns, pd.MultiIndex) else data[["Close"]]
    if not isinstance(data.columns, pd.MultiIndex):
        close.columns = list(tickers)[:1]
    rows = []
    for t in tickers:
        s = close[t].dropna() if t in close else pd.Series(dtype=float)
        if len(s) < 30:
            rows.append({"Ticker": t, "Best quad": None, "Note": "No data from Yahoo"})
            continue
        ret = s.pct_change().dropna()
        quad = quad_for_dates(ret.index)
        avg = ret.groupby(quad).mean()
        avg = {q: avg.get(q, np.nan) for q in (1, 2, 3, 4)}
        order = sorted((q for q in avg if pd.notna(avg[q])), key=lambda q: -avg[q])
        first = s.index[0]
        note = "" if first <= pd.Timestamp(DEFAULT_START) else \
            f"Listed after {pd.Timestamp(DEFAULT_START):%b %d, %Y}: shorter history"
        rows.append({
            "Ticker": t, "Best quad": order[0] if order else None,
            "Bucket": REGIMES[order[0] - 1] if order else None,
            "getETF rank order": "-".join(f"Q{q}" for q in order),
            **{f"Q{q} avg daily %": round(avg[q] * 100, 3) if pd.notna(avg[q]) else None
               for q in (1, 2, 3, 4)},
            "Data since": f"{first:%Y-%m-%d}", "Note": note,
        })
    df = pd.DataFrame(rows)
    df["Best quad"] = df["Best quad"].astype("Int64")
    return df
