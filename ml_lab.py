"""
ML everything: one machine-learning setup that uses every signal on the site.

What it does
------------
1. Builds one daily table with every input the site has: each bucket's momentum, volatility
   and BUY/SELL votes, your 20-stock regime vote, the VIX family (VIX/VIX3M, VIX9D, VVIX,
   SKEW), dealer gamma, the Lab's GDP/CPI quad, the class 137A OECD quad, all 13 Cboe indexes
   (Tactical RSI and Z-score flows, plus the correlation composite), the credit and growth
   ratios from Warning signals, the yield curve and the options-expiration calendar.
2. Trains three models, walk-forward (each year is predicted by a model that only saw
   earlier years):
   - Rotation: which buckets will beat the others over the next month -> hold the top 2.
   - Timing: will the buckets beat T-bills over the next month -> how much to invest.
   - Crash warning: chance that QQQ falls 5% or more at some point in the next month.
3. Tunes itself every year using only the past: it tries a few model settings, then drops
   any group of inputs that made the last two years' predictions worse.
4. Measures how much each group of inputs helped on the years it never saw.

Run it with:  python ml_lab.py            (writes ml_all.json and appends ml_live.csv)
              python ml_lab.py --dump     (also saves the full table to research/)
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

import cboe
import data_sources as ds
import lab
import macro_lab as ml_macro
import regime_model as rm

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_FILE = os.path.join(HERE, "ml_all.json")
LIVE_FILE = os.path.join(HERE, "ml_live.csv")
DATASET_FILE = os.path.join(HERE, "research", "ml_dataset.csv.gz")
REGIMES = lab.REGIMES
HORIZON = 21                                # trading days ahead (about a month)
FIRST_YEAR = 2013                           # first year predicted out of sample
VERSION = "1"

RATIO_PAIRS = {"credit": ("HYG", "IEF"), "copper_gold": ("CPER", "GLD"),
               "lumber_gold": ("WOOD", "GLD"), "small_large": ("IWM", "SPY"),
               "breadth": ("RSP", "SPY")}
VOL_TICKERS = ["^VIX", "^VIX3M", "^VIX9D", "^VVIX", "^SKEW", "^IRX", "^TNX"]
SOURCES = {"wf": "Walk-forward picks", "etf": "Sector ETFs"}

# Per-bucket inputs (one value per bucket per day)
BUCKET_GROUPS = {
    "Momentum (relative strength)": ["rs10", "rs20", "rs60"],
    "Bucket volatility": ["vol20"],
    "Stock BUY/SELL votes": ["votes", "votes19"],
    "Your 20-stock regime vote": ["own_score"],
    "Bucket identity": ["bucket_1", "bucket_2", "bucket_3", "bucket_4"],
}
# Market-wide inputs (one value per day); filled in by build_dataset
MARKET_GROUPS = {
    "Your 20-stock regime vote": ["own_q1", "own_q2", "own_q3", "own_q4"],
    "VIX term structure": ["vix_ratio5", "vix9d_ratio5", "vix_level", "vix_chg20"],
    "VVIX and SKEW": ["vvix", "skew_rank"],
    "Dealer gamma (GEX)": ["gex"],
    "GDP/CPI quad (Lab)": ["macro_1", "macro_2", "macro_3", "macro_4"],
    "OECD quad (class 137A)": ["oecd_1", "oecd_2", "oecd_3", "oecd_4", "gplus_chg",
                               "cpi_yoy", "cpi_chg"],
    "Implied correlation (Cboe)": [f"{t.lower()}_{k}" for t in ds.COR_SERIES
                                   for k in ("z", "rsi")] + ["cor_composite"],
    "Options strategies (Cboe)": [f"{t.lower()}_{k}" for t in
                                  ("LTV", "PUTY", "PUT", "PPUT", "BXM", "RXM", "CNDR")
                                  for k in ("z", "rsi")],
    "Credit and growth ratios": [f"{p}_{n}" for p in RATIO_PAIRS for n in (20, 65)],
    "Yield curve": ["curve", "curve_chg60"],
    "Options expiration": ["week_after", "days_to_opex"],
}
GROUPS = sorted(set(BUCKET_GROUPS) | set(MARKET_GROUPS))


def market_cols():
    return [c for cols in MARKET_GROUPS.values() for c in cols]


def bucket_cols():
    return [c for cols in BUCKET_GROUPS.values() for c in cols]


# ----------------------------------------------------------------------------------
# 1. The table
# ----------------------------------------------------------------------------------
def download(tickers, start="2005-01-01", tries=3):
    import yfinance as yf
    for attempt in range(tries):
        try:
            data = yf.download(tickers, start=start, auto_adjust=False, progress=False)
            adj = data["Adj Close"]
            if len(adj.dropna(how="all")) > 1000:
                return adj
        except Exception as err:
            print("Download failed:", err, flush=True)
        time.sleep(20 * (attempt + 1))
    raise RuntimeError("Couldn't download prices from Yahoo Finance")


def align(s, index, limit=5):
    """A series on its own dates, carried onto the stock-market days (at most `limit` days)."""
    s = s.dropna()
    return s.reindex(s.index.union(index)).ffill(limit=limit).reindex(index)


def days_to_next(index, dates):
    dates = np.sort(pd.DatetimeIndex(dates).values)
    pos = np.searchsorted(dates, index.values, side="left")
    nxt = np.where(pos < len(dates), dates[np.minimum(pos, len(dates) - 1)], np.datetime64("NaT"))
    return pd.Series((pd.DatetimeIndex(nxt) - index).days, index=index, dtype=float)


def build_dataset(px=None, gex=None, gdp_cpi=None):
    """Every input and every answer, one row per stock-market day since 2005."""
    own = rm.BUCKETS
    stocks = [t for v in own.values() for t in v]
    core = sorted(set(stocks) | set(t for v in lab.ETF_BUCKETS.values() for t in v)
                  | set(lab.BENCHMARKS))
    pair_tk = sorted(set(t for p in RATIO_PAIRS.values() for t in p) - set(core))
    if px is None:
        px = download(core + pair_tk + VOL_TICKERS)
    prices = px[[t for t in core if t in px and px[t].notna().any()]].dropna(how="all")
    index = prices.index
    col = lambda t: align(px[t], index) if t in px else pd.Series(np.nan, index=index)  # noqa: E731
    vix = col("^VIX")
    cash = lab.tbill_daily(px["^IRX"], index)
    quad = lab.quad_for_dates(index)
    candidates = lab.candidates_for(own, prices)
    votes = pd.DataFrame({t: rm.stock_signals(prices[t], vix)["vote"] for t in candidates})
    wf = lab.walk_forward_buckets(prices[candidates], quad, range(2010, index[-1].year + 1))
    sources = {"wf": wf, "etf": lab.ETF_BUCKETS}
    rets = prices.pct_change(fill_method=None)

    out = {}
    # Your 20-stock model (bottom-up vote), computed for every day since 2005
    _, _, own_score, own_win = rm.build_regimes(prices[[t for t in stocks if t in prices]],
                                                pd.DataFrame({t: vix for t in stocks
                                                              if t in prices}))
    for i, r in enumerate(REGIMES):
        out[f"own_q{i + 1}"] = (own_win == i + 1).astype(float).where(own_win.notna())
    out["own_winner"] = own_win

    # Per-bucket inputs and answers, for each bucket source
    for s, source in sources.items():
        br = lab.bucket_matrix(rets, source, index)
        feats = {}
        for lb in (10, 20, 60):
            b = lab.bucket_matrix(prices / prices.shift(lb) - 1, source, index)
            feats[f"rs{lb}"] = b.sub(b.mean(axis=1), axis=0)
        feats["vol20"] = br.rolling(20).std() * np.sqrt(252)
        v = lab.bucket_matrix(votes, source, index)
        feats["votes"], feats["votes19"] = v, v.rolling(19).mean()
        feats["own_score"] = pd.DataFrame({r: own_score[r] for r in REGIMES}, index=index)
        for name, frame in feats.items():
            for r in REGIMES:
                out[f"{s}|{name}|{r}"] = frame[r]
        for r in REGIMES:
            out[f"{s}|ret|{r}"] = br[r]
        out[f"bench|ew_{s}"] = br.mean(axis=1)

    # VIX family
    vix3m, vix9d = col("^VIX3M"), col("^VIX9D")
    out["vix_ratio5"] = (vix / vix3m).rolling(5).mean()
    out["vix9d_ratio5"] = (vix9d / vix).rolling(5).mean()
    out["vix_level"] = vix
    out["vix_chg20"] = vix / vix.shift(20) - 1
    out["vvix"] = col("^VVIX") / 100
    skew = col("^SKEW")
    out["skew_rank"] = lab.past_year_rank(skew) if skew.notna().sum() > 300 else np.nan

    # Dealer gamma (published after the close, so it's used the next day)
    if gex is None:
        try:
            gex = lab.fetch_gex()["gex"]
        except Exception as err:
            print("No gamma data:", err, flush=True)
    out["gex"] = (align(gex, index).shift(1) / 1e9) if gex is not None else np.nan

    # GDP/CPI quad (the Lab's method, from the day each number was published)
    gdp, cpi = gdp_cpi if gdp_cpi is not None else lab.saved_macro()
    mq, _ = lab.macro_quads(gdp, cpi, index)
    for q in (1, 2, 3, 4):
        out[f"macro_{q}"] = (mq == q).astype(float).where(mq.notna())

    # Class 137A quad: OECD GDP+ and CPI inflation, monthly, counted from mid next month
    oecd, fred = ds.load_oecd(), ds.load_fred_extra()
    cpi_full = fred.get("CPIAUCSL", cpi)
    if len(oecd):
        gplus = ml_macro.gdp_plus(oecd)
        infl = ml_macro.cpi_yoy(cpi_full)
        oq = ml_macro.to_daily(ml_macro.quads_from(gplus, infl), index)
        for q in (1, 2, 3, 4):
            out[f"oecd_{q}"] = (oq == q).astype(float).where(oq.notna())
        out["gplus_chg"] = ml_macro.to_daily(gplus.diff(), index)
        out["cpi_yoy"] = ml_macro.to_daily(infl, index)
        out["cpi_chg"] = ml_macro.to_daily(infl.diff(), index)

    # Cboe: Tactical flows for every index, and the correlation composite
    cb = ds.load_cboe()
    for t in ds.CBOE_SERIES:
        if t in cb and cb[t].notna().sum() > 60:
            out[f"{t.lower()}_z"] = align(cboe.z_10d(cb[t]), index, 3)
            out[f"{t.lower()}_rsi"] = align(cboe.rsi_10d(cb[t]), index, 3)
    if len(cb):
        out["cor_composite"] = align(cboe.composite(cb), index, 3)

    # Credit and growth ratios (Warning signals), as % changes over 20 and 65 days
    for name, (a, b) in RATIO_PAIRS.items():
        ratio = col(a) / col(b)
        for n in (20, 65):
            out[f"{name}_{n}"] = ratio / ratio.shift(n) - 1

    # Yield curve: 10-year minus 3-month
    curve = lab.yield_pct(col("^TNX")) - lab.yield_pct(col("^IRX"))
    out["curve"], out["curve_chg60"] = curve, curve - curve.shift(60)

    # Options expiration calendar
    cal = lab.expiration_calendar(2005, index[-1].year + 1)
    out["week_after"] = lab.expiration_flags(index, cal)["week_after"].astype(float)
    monthly = cal.loc[cal["Event"] != "VIX expiration", "Date"]
    out["days_to_opex"] = days_to_next(index, monthly)

    # Answers and benchmarks
    out["cash"] = cash.reindex(index).fillna(0)
    for b in lab.BENCHMARKS:
        if b in prices:
            out[f"bench|{b}"] = rets[b]
            out[f"px|{b}"] = prices[b]
    # The Lab's optimized pick, exactly as the Tracker runs it
    extras = {"vix_ratio": vix / vix3m, "macro": mq}
    br_wf = lab.bucket_matrix(rets, wf, index)
    w_opt = lab.top_weights(lab.score_matrix("rs", None, prices, wf, index, 60, 10), 2)
    e_opt = lab.exposure_series(index, w_opt, {"Macro check", "Fear buy"}, extras, br_wf)
    out["bench|opt_pick"] = lab.rotation_returns(w_opt, br_wf, cash, e_opt, 1, 0.0005)

    data = pd.DataFrame(out, index=index)
    for c in market_cols():
        if c not in data:
            data[c] = np.nan
    members = {s: {str(y): v for y, v in src.items()} if s == "wf" else src
               for s, src in sources.items()}
    return data, members


def save_dataset(data, members, path=DATASET_FILE):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data.astype("float64").to_csv(path, float_format="%.6g", index_label="Date",
                                  compression="gzip")
    with open(path.replace(".csv.gz", "_members.json"), "w") as f:
        json.dump(members, f)


def load_dataset(path=DATASET_FILE):
    data = pd.read_csv(path, index_col=0, parse_dates=True)
    with open(path.replace(".csv.gz", "_members.json")) as f:
        members = json.load(f)
    return data, members


if __name__ == "__main__":
    t0 = time.time()
    data, members = build_dataset()
    print(f"Table: {data.shape[0]} days x {data.shape[1]} columns, "
          f"{data.index[0]:%Y-%m-%d} to {data.index[-1]:%Y-%m-%d} ({time.time() - t0:.0f}s)",
          flush=True)
    if "--dump" in sys.argv:
        save_dataset(data, members)
        print("Saved", DATASET_FILE, flush=True)
