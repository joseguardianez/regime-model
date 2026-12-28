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
import validation

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_FILE = os.path.join(HERE, "ml_all.json")
LIVE_FILE = os.path.join(HERE, "ml_live.csv")
DATASET_FILE = os.path.join(HERE, "research", "ml_dataset.csv.gz")
REGIMES = lab.REGIMES
HORIZON = 21                                # trading days ahead (about a month)
FIRST_YEAR = 2013                           # first year predicted out of sample
VERSION = "2"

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
                return lab.fill_missing(adj, tickers, start)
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


# ----------------------------------------------------------------------------------
# 2. Models
# ----------------------------------------------------------------------------------
GROUP_INFO = {
    "Momentum (relative strength)": "Each bucket's 10, 20 and 60-day return minus the average "
                                    "of all four buckets.",
    "Bucket volatility": "How much each bucket has been swinging (20-day volatility).",
    "Stock BUY/SELL votes": "Share of each bucket's stocks voting BUY (MACD + RSI, switched by "
                            "VIX), today and averaged over 19 days.",
    "Your 20-stock regime vote": "Your original model: each regime's smoothed score and which "
                                 "regime is winning today.",
    "Bucket identity": "Which bucket a row is (lets the model learn that some buckets simply "
                       "do better).",
    "Market trend": "QQQ and the 4-bucket average: 20 and 60-day return, 20-day volatility "
                    "and distance from the 1-year high.",
    "VIX term structure": "VIX vs VIX3M and VIX9D vs VIX (5-day averages), VIX level and its "
                          "20-day change.",
    "VVIX and SKEW": "Volatility of VIX, and where the SKEW index (price of crash protection) "
                     "ranks in its past year.",
    "Dealer gamma (GEX)": "SqueezeMetrics dealer gamma in $ billions (from the day before).",
    "GDP/CPI quad (Lab)": "The Lab's quad from real GDP and CPI, from the day each was "
                          "published.",
    "OECD quad (class 137A)": "The class quad from OECD GDP+ and CPI inflation, plus their "
                              "monthly changes and the inflation rate.",
    "Implied correlation (Cboe)": "Tactical RSI and Z-score flows of COR1M, COR3M and the "
                                  "10/30/70/90-day series, plus the correlation composite.",
    "Options strategies (Cboe)": "Tactical flows of left-tail volatility (LTV) and the put-write, "
                                 "protective-put, buy-write, risk-reversal and condor indexes.",
    "Credit and growth ratios": "20 and 65-day changes of junk bonds vs Treasuries, copper vs "
                                "gold, lumber vs gold, small vs large caps and equal-weight vs "
                                "regular S&P 500.",
    "Yield curve": "10-year minus 3-month Treasury yield, and its 60-day change.",
    "Options expiration": "Whether it's the week after monthly expiration, and days until the "
                          "next one.",
}
TREND_COLS = ["qqq_ret20", "qqq_ret60", "qqq_vol20", "qqq_off_high", "ew_ret20", "ew_ret60",
              "ew_vol20"]
CONFIGS = {
    "shallow": dict(max_iter=150, learning_rate=0.05, max_depth=3, min_samples_leaf=300,
                    l2_regularization=2.0),
    "medium": dict(max_iter=250, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=200,
                   l2_regularization=1.0),
    "stumps": dict(max_iter=300, learning_rate=0.05, max_depth=1, min_samples_leaf=400,
                   l2_regularization=1.0),
}
# The model the site uses. Every other combination is still computed and shown, but none
# beat this one out of sample: rotating between buckets (trees or linear) and timing the
# market with return forecasts both did worse than holding all 4 and sizing by a
# volatility forecast. Picking whichever setup did best lately did worse still.
FINAL = "All 4 buckets equally · Vol target (forecast)"
FINAL_GAUGE = "Logistic, 7 key inputs"
DROP_MARGIN = 0.002     # a group is dropped only if leaving it out helps by at least this much
COST = 0.0005


def add_trend(data, s):
    """Market-trend inputs for bucket source s."""
    d = pd.DataFrame(index=data.index)
    q = data["px|QQQ"]
    ew = (1 + data[f"bench|ew_{s}"].fillna(0)).cumprod()
    d["qqq_ret20"], d["qqq_ret60"] = q / q.shift(20) - 1, q / q.shift(60) - 1
    d["qqq_vol20"] = data["bench|QQQ"].rolling(20).std() * np.sqrt(252)
    d["qqq_off_high"] = q / q.rolling(252, min_periods=60).max() - 1
    d["ew_ret20"], d["ew_ret60"] = ew / ew.shift(20) - 1, ew / ew.shift(60) - 1
    d["ew_vol20"] = data[f"bench|ew_{s}"].rolling(20).std() * np.sqrt(252)
    return d


def groups_for(kind):
    g = dict(MARKET_GROUPS)
    g["Market trend"] = TREND_COLS
    if kind == "rotation":
        g = {**{k: list(v) for k, v in g.items()}}
        for k, v in BUCKET_GROUPS.items():
            g[k] = g.get(k, []) + v
    return g


def forward_log(ret, h=HORIZON):
    fwd = np.log1p(ret.fillna(0)).rolling(h).sum().shift(-h)
    return fwd.where(ret.notna().rolling(h).sum().shift(-h) >= h * 0.8)


def rotation_panel(data, s):
    idx = data.index
    br = data[[f"{s}|ret|{r}" for r in REGIMES]].copy()
    br.columns = REGIMES
    fwd = forward_log(br)
    rel = fwd.sub(fwd.mean(axis=1), axis=0)
    market = pd.concat([data[market_cols()], add_trend(data, s)], axis=1)
    frames = []
    for i, r in enumerate(REGIMES):
        df = pd.DataFrame({f: data[f"{s}|{f}|{r}"] for f in
                           ("rs10", "rs20", "rs60", "vol20", "votes", "votes19", "own_score")},
                          index=idx)
        for j in range(4):
            df[f"bucket_{j + 1}"] = float(i == j)
        df = pd.concat([df, market], axis=1)
        df["target"], df["date"], df["bucket"] = rel[r], idx, r
        frames.append(df[df["rs60"].notna()])
    return pd.concat(frames, ignore_index=True), br


def market_panel(data, s, target):
    df = pd.concat([data[market_cols()], add_trend(data, s)], axis=1)
    df["target"], df["date"] = target, data.index
    return df[df["ew_ret60"].notna()].reset_index(drop=True)


def daily_ic(df, pred):
    """Average, over days, of the rank correlation between predictions and outcomes across
    buckets (rotation), or the plain rank correlation over time (one row per day)."""
    if "bucket" in df:
        p = pd.DataFrame({"d": df["date"].values, "p": pred, "t": df["target"].values}).dropna()
        if p.empty:
            return np.nan
        p["pr"] = p.groupby("d")["p"].rank()
        p["tr"] = p.groupby("d")["t"].rank()
        p["pr"] -= p.groupby("d")["pr"].transform("mean")
        p["tr"] -= p.groupby("d")["tr"].transform("mean")
        num = (p["pr"] * p["tr"]).groupby(p["d"]).sum()
        den = np.sqrt((p["pr"] ** 2).groupby(p["d"]).sum() * (p["tr"] ** 2).groupby(p["d"]).sum())
        return float((num / den.replace(0, np.nan)).mean())
    m = ~np.isnan(pred) & df["target"].notna().values
    return float(pd.Series(pred[m]).rank().corr(df["target"][m].rank().reset_index(drop=True)))


def auc(y, p):
    from sklearn.metrics import roc_auc_score
    m = ~np.isnan(p) & ~np.isnan(y)
    if m.sum() < 50 or len(set(y[m])) < 2:
        return np.nan
    return float(roc_auc_score(y[m], p[m]))


def make_model(kind, cfg, seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    cls = HistGradientBoostingClassifier if kind == "warning" else HistGradientBoostingRegressor
    return cls(random_state=seed, **CONFIGS[cfg])


class Fitted:
    """A trained model plus the inputs it used (inputs with no data yet are skipped)."""

    def __init__(self, kind, cfg, tr, cols, seed=0):
        self.kind = kind
        self.cols = [c for c in cols if tr[c].nunique(dropna=True) > 1]
        self.model = make_model(kind, cfg, seed).fit(tr[self.cols], tr["target"])

    def predict(self, df):
        if self.kind == "warning":
            return self.model.predict_proba(df[self.cols])[:, 1]
        return self.model.predict(df[self.cols])


def fit_predict(kind, cfg, tr, te, cols, seed=0):
    m = Fitted(kind, cfg, tr, cols, seed)
    return m, m.predict(te)


def score(kind, df, pred):
    return auc(df["target"].values, pred) if kind == "warning" else daily_ic(df, pred)


def usable(cols, df):
    return [c for c in cols if c in df and df[c].notna().any()]


def walk_forward(kind, panel, groups, index, years, fast=False, seed=0):
    """For each year: pick settings and inputs on the two years before it (using a model
    trained on everything earlier), then train on all earlier data and predict the year.
    A one-month gap before each cut keeps any answer from leaking in."""
    preds = pd.Series(np.nan, index=panel.index)
    log, importance = [], {g: [] for g in groups}
    all_cols = usable([c for cols in groups.values() for c in cols], panel)
    rng = np.random.default_rng(seed)
    for y in years:
        cut = index.searchsorted(pd.Timestamp(f"{y}-01-01"))
        if cut <= HORIZON + 1 or cut >= len(index):
            continue
        train_end = index[cut - HORIZON - 1]
        vcut = index.searchsorted(pd.Timestamp(f"{y - 2}-01-01"))
        inner_end = index[max(vcut - HORIZON - 1, 0)]
        tr = panel[(panel["date"] <= train_end) & panel["target"].notna()]
        te = panel[panel["date"].dt.year == y]
        itr = panel[(panel["date"] <= inner_end) & panel["target"].notna()]
        va = panel[(panel["date"] >= index[vcut]) & (panel["date"] <= train_end)
                   & panel["target"].notna()]
        if te.empty or len(tr) < 1000:
            continue
        cfg, cols, dropped, vscore = "shallow", all_cols, [], np.nan
        if len(itr) >= 1000 and len(va) >= 200:
            # 1) settings
            tries = ["shallow"] if fast else list(CONFIGS)
            vs = {c: score(kind, va, fit_predict(kind, c, itr, va, all_cols, seed)[1])
                  for c in tries}
            cfg = max(vs, key=lambda c: -np.inf if np.isnan(vs[c]) else vs[c])
            vscore = vs[cfg]
            # 2) leave out each group; drop the ones that made the past two years worse
            if not fast:
                for g, gcols in groups.items():
                    gc = [c for c in gcols if c in all_cols]
                    if not gc or len(gc) == len(all_cols):
                        continue
                    keep = [c for c in all_cols if c not in gc]
                    v = score(kind, va, fit_predict(kind, cfg, itr, va, keep, seed)[1])
                    if not np.isnan(v) and v > vscore + DROP_MARGIN:
                        dropped.append(g)
                if dropped:
                    keep = [c for c in all_cols
                            if not any(c in groups[g] for g in dropped)]
                    v = score(kind, va, fit_predict(kind, cfg, itr, va, keep, seed)[1])
                    if not np.isnan(v) and v >= vscore:
                        cols, vscore = keep, v
                    else:
                        dropped = []
        model, p = fit_predict(kind, cfg, tr, te, cols, seed)
        preds.loc[te.index] = p
        tscore = score(kind, te, p)
        log.append({"year": y, "settings": cfg, "dropped": dropped,
                    "past 2 years": vscore, "this year": tscore})
        # How much each group mattered this year: scramble it across days, see what's lost
        if not fast and not np.isnan(tscore):
            dates = te["date"].values
            ud = np.unique(dates)
            for g, gcols in groups.items():
                gc = [c for c in gcols if c in cols]
                if not gc:
                    importance[g].append((y, 0.0, len(ud)))
                    continue
                perm = dict(zip(ud, rng.permutation(ud)))
                shuffled = te.copy()
                if "bucket" in te:
                    key = te.set_index(["date", "bucket"])[gc]
                    look = [(perm[d], b) for d, b in zip(dates, te["bucket"].values)]
                    vals = key.reindex(look).to_numpy()
                    orig = te[gc].to_numpy()
                    shuffled[gc] = np.where(np.isnan(vals), orig, vals)
                else:
                    key = te.set_index("date")[gc]
                    shuffled[gc] = key.reindex([perm[d] for d in dates]).to_numpy()
                ps = model.predict(shuffled)
                importance[g].append((y, tscore - score(kind, te, ps), len(ud)))
    imp = {g: (float(np.average([v for _, v, _ in rows], weights=[w for _, _, w in rows]))
               if rows else np.nan) for g, rows in importance.items()}
    return preds, pd.DataFrame(log), imp


def to_wide(panel, preds):
    df = pd.DataFrame({"date": panel["date"], "bucket": panel["bucket"], "p": preds})
    return df.pivot_table(index="date", columns="bucket", values="p").reindex(columns=REGIMES)


def stats_table(curves, cash, periods):
    rows = []
    for name, r in curves.items():
        row = {"Strategy": name}
        for label, (a, b) in periods.items():
            st_ = lab.stats(r.loc[a:b], cash)
            row.update({f"{label} per year": st_["Per year"], f"{label} Sharpe": st_["Sharpe"],
                        f"{label} worst drop": st_["Worst drop"]})
        rows.append(row)
    return pd.DataFrame(rows)


def linear_walk_forward(X, y, index, years, classify=False, alpha=10.0):
    """Ridge (or logistic) regression on standardized inputs, retrained every January on
    everything before it (with the same one-month gap)."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    dates = X["date"] if "date" in X else pd.Series(X.index, index=X.index)
    feats = [c for c in X.columns if c not in ("date", "bucket", "target")]
    pred = pd.Series(np.nan, index=X.index)
    for yr in years:
        cut = index.searchsorted(pd.Timestamp(f"{yr}-01-01"))
        if cut <= HORIZON + 1 or cut >= len(index):
            continue
        tr = (dates <= index[cut - HORIZON - 1]) & y.notna()
        te = dates.dt.year == yr if hasattr(dates, "dt") else dates.year == yr
        cols = [c for c in feats if X.loc[tr, c].nunique() > 1]
        if tr.sum() < 500 or not te.any() or not cols:
            continue
        last = (LogisticRegression(C=1 / alpha, max_iter=1000) if classify
                else Ridge(alpha=alpha))
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), last)
        model.fit(X.loc[tr, cols], y[tr])
        pred[te] = (model.predict_proba(X.loc[te, cols])[:, 1] if classify
                    else model.predict(X.loc[te, cols]))
    return pred


def trailing_choice(candidates, metric, index, start, window=504):
    """At the start of each month, pick the candidate whose out-of-sample results over the
    past `window` trading days were best. Returns the daily choice (by name)."""
    choice = pd.Series(np.nan, index=index, dtype=object)
    months = pd.Series(index, index=index).groupby([index.year, index.month]).first()
    names = list(candidates)
    current = names[0]
    for first in months:
        if first < pd.Timestamp(start):
            continue
        pos = index.get_loc(first)
        past = index[max(0, pos - window):pos]
        if len(past) >= window * 0.9:
            scores = {n: metric(n, past) for n in names}
            scores = {n: v for n, v in scores.items() if not np.isnan(v)}
            if scores:
                current = max(scores, key=scores.get)
        choice[(index >= first)] = current
    return choice


def fit_all(data, members, fast=False, seed=0):
    t0 = time.time()
    index = data.index
    years = list(range(FIRST_YEAR, index[-1].year + 1))
    cash = data["cash"]
    start = f"{FIRST_YEAR}-01-01"
    select_from = f"{FIRST_YEAR + 2}-01-01"      # needs two years of out-of-sample results
    curves, logs, imps, today, live, cand_stats, picks_hist = {}, {}, {}, {}, [], {}, {}
    checks = {}
    for s, label in SOURCES.items():
        br = data[[f"{s}|ret|{r}" for r in REGIMES]].copy()
        br.columns = REGIMES
        ew = data[f"bench|ew_{s}"]
        # ---- Which buckets: candidates ------------------------------------------------
        panel, _ = rotation_panel(data, s)
        p, log, imp = walk_forward("rotation", panel, groups_for("rotation"), index, years,
                                   fast, seed)
        logs[f"Rotation · {label}"], imps[f"Rotation · {label}"] = log, imp
        gbm = to_wide(panel, p).reindex(index).rolling(5, min_periods=1).mean()
        lin_p = linear_walk_forward(panel, panel["target"], index, years, alpha=1000.0)
        lin = to_wide(panel, lin_p).reindex(index).rolling(5, min_periods=1).mean()
        ranks = gbm.rank(axis=1, ascending=False)
        tilt = ranks.replace({1: 0.4, 2: 0.3, 3: 0.2, 4: 0.1}).where(gbm.notna())
        weights = {"All 4 buckets equally": pd.DataFrame(0.25, index=index, columns=REGIMES),
                   "Top 2 by boosted trees": lab.top_weights(gbm, 2),
                   "Tilt by boosted trees (40/30/20/10)": tilt,
                   "Top 2 by linear model": lab.top_weights(lin, 2)}
        print(f"rotation {s}: {time.time() - t0:.0f}s", flush=True)
        # ---- How much to invest: candidates --------------------------------------------
        logvol = lambda n: np.log(ew.rolling(n).std() * np.sqrt(252))  # noqa: E731
        har = pd.DataFrame({"rv5": logvol(5), "rv20": logvol(20), "rv60": logvol(60),
                            "vix": np.log(data["vix_level"]), "vr": data["vix_ratio5"],
                            "v9": data["vix9d_ratio5"]}, index=index)
        fut_vol = np.log(ew.rolling(HORIZON).std().shift(-HORIZON) * np.sqrt(252))
        vol_fc = np.exp(linear_walk_forward(har, fut_vol, index, years, alpha=1.0))
        target = forward_log(ew) - np.log1p(cash).rolling(HORIZON).sum().shift(-HORIZON)
        mp = market_panel(data, s, target)
        pt, logt, impt = walk_forward("timing", mp, groups_for("timing"), index, years,
                                      fast, seed)
        logs[f"Timing · {label}"], imps[f"Timing · {label}"] = logt, impt
        signal = pd.Series(pt.values, index=mp["date"]).reindex(index).rolling(5, min_periods=1).mean()
        sizes = {"Always fully invested": pd.Series(1.0, index=index),
                 "Vol target (last 20 days)": (lab.VOL_TARGET / np.exp(logvol(20))).clip(upper=1.0),
                 "Vol target (forecast)": (lab.VOL_TARGET / vol_fc).clip(upper=1.0),
                 "Boosted-tree timing": pd.Series(np.where(signal > 0, 1.0, 0.5),
                                                  index=index).where(signal.notna())}
        print(f"sizing {s}: {time.time() - t0:.0f}s", flush=True)
        # ---- Every combination, then the self-picking version ---------------------------
        combo = {}
        for wn, w in weights.items():
            for en, e in sizes.items():
                combo[f"{wn} · {en}"] = lab.rotation_returns(w.fillna(0.25), br, cash,
                                                             e.fillna(1.0), 1, COST)
        combo = pd.DataFrame(combo)
        sharpe = lambda n, past: lab.stats(combo[n].reindex(past), cash)["Sharpe"]  # noqa: E731
        choice = trailing_choice(list(combo), sharpe, index, select_from)
        final = pd.Series(np.nan, index=index)
        for name in combo:
            m = (choice == name).values
            final[m] = combo[name].values[m]
        final = final.where(choice.notna(), combo.iloc[:, 0])      # before 2015: equal weight
        model = combo[FINAL]
        curves[f"ML model ({label})"] = model
        curves[f"Self-picking, best of 16 lately ({label})"] = final
        curves[f"4 buckets equally ({label})"] = ew
        st_all = {n: lab.stats(combo[n].loc[select_from:], cash) for n in combo}
        cand_stats[label] = [{"Setup": n, "Per year": v["Per year"], "Sharpe": v["Sharpe"],
                              "Worst drop": v["Worst drop"],
                              "Months picked": int((choice.loc[select_from:].groupby(
                                  choice.loc[select_from:].index.to_period("M")).first()
                                  == n).sum())}
                             for n, v in st_all.items()]
        sp = lab.stats(final.loc[select_from:], cash)
        cand_stats[label].append({"Setup": "Self-picking: whichever of the 16 did best over the "
                                           "past 2 years", "Per year": sp["Per year"],
                                  "Sharpe": sp["Sharpe"], "Worst drop": sp["Worst drop"],
                                  "Months picked": None})
        # ---- How sure can we be? (validation.py) -----------------------------------------
        span = slice(select_from, None)
        simple = "All 4 buckets equally · Vol target (last 20 days)"
        vs_ew = validation.compare(model.loc[span], ew.loc[span], cash)
        sharpes = {k: v["Sharpe"] for k, v in st_all.items() if np.isfinite(v["Sharpe"])}
        plain = st_all["All 4 buckets equally · Always fully invested"]["Sharpe"]
        checks[label] = {
            "model": FINAL, "simple": simple,
            "model_vs_equal": vs_ew,
            "simple_vs_equal": validation.compare(combo[simple].loc[span], ew.loc[span], cash),
            "selfpick_vs_equal": validation.compare(final.loc[span], ew.loc[span], cash),
            "drops": {"model": validation.drawdowns(model.loc[span]),
                      "equal": validation.drawdowns(ew.loc[span])},
            "tried": combo.shape[1], "best_setup": max(sharpes, key=sharpes.get),
            "best_gap": max(sharpes.values()) - plain,
            "luck_bar": validation.luck_bar(combo.shape[1] - 1, vs_ew["sharpe_gap_sd"])}
        monthly = choice.dropna().groupby(choice.dropna().index.to_period("M")).first()
        picks_hist[label] = {str(k): v for k, v in monthly.items()}
        # ---- Today ---------------------------------------------------------------------
        last = index[-1]
        cur = FINAL
        wn, en = cur.split(" · ")
        w_now = weights[wn].reindex(index).ffill().iloc[-1].fillna(0.25)
        e_now = float(sizes[en].reindex(index).ffill().iloc[-1])
        mem = members[s]
        if s == "wf":
            yrs = sorted(int(k) for k in mem if int(k) <= last.year)
            mem = mem[str(yrs[-1])] if yrs else {}
        today[label] = {"date": f"{last:%Y-%m-%d}", "setup": cur,
                        "weights": {r: float(w_now[r]) for r in REGIMES},
                        "names": {r: mem.get(r, []) for r in REGIMES if w_now[r] > 0},
                        "invested": e_now,
                        "tree_scores": {r: float(gbm[r].dropna().iloc[-1]) if gbm[r].notna().any()
                                        else None for r in REGIMES},
                        "self_pick": choice.iloc[-1],
                        "timing_signal": float(signal.dropna().iloc[-1]),
                        "vol_forecast": float(vol_fc.dropna().iloc[-1])}
        live.append({"date": f"{last:%Y-%m-%d}", "version": VERSION, "source": label,
                     "setup": cur, "weights": " ".join(f"{r[:4]}={w_now[r]:.2f}" for r in REGIMES),
                     "invested": round(e_now, 2)})

    # ---- Crash warning: chance QQQ falls 5%+ at some point in the next month ----------
    q = data["px|QQQ"]
    fwd_min = pd.concat([q.shift(-k) for k in range(1, HORIZON + 1)], axis=1).min(axis=1)
    crash = ((fwd_min / q - 1) <= -0.05).astype(float).where(q.shift(-HORIZON).notna())
    wp = market_panel(data, "etf", crash)
    pw, logw, impw = walk_forward("warning", wp, groups_for("timing"), index, years, fast, seed)
    logs["Crash warning"], imps["Crash warning"] = logw, impw
    mk = pd.concat([data[market_cols()], add_trend(data, "etf")], axis=1)
    small = ["vix_level", "vix_ratio5", "credit_65", "qqq_off_high", "qqq_vol20",
             "cor_composite", "vvix"]
    gauges = {"Boosted trees, every input": pd.Series(pw.values, index=wp["date"]).reindex(index),
              "Logistic, 7 key inputs": linear_walk_forward(mk[small], crash, index, years,
                                                            True, 100.0),
              "Logistic, VIX only": linear_walk_forward(mk[["vix_level"]], crash, index,
                                                        years, True, 1.0)}
    auc_of = lambda n, past: auc(crash.reindex(past).values, gauges[n].reindex(past).values)  # noqa: E731
    g_choice = trailing_choice(list(gauges), auc_of, index, select_from)
    picked = pd.Series(np.nan, index=index)
    for n, g in gauges.items():
        picked[(g_choice == n).values] = g[(g_choice == n).values]
    prob = gauges[FINAL_GAUGE]
    oos = prob.notna() & crash.notna() & (index >= pd.Timestamp(select_from))
    rules = {**gauges, "Self-picking (best gauge over the past 2 years)": picked,
             "COR1M Z-score (early-warning rule)": data["cor1m_z"],
             "Correlation composite": data["cor_composite"],
             "VIX / VIX3M (5-day)": data["vix_ratio5"],
             "Credit (junk vs Treasuries, 65d, falling)": -data["credit_65"]}
    rule_auc = {k: auc(crash[oos].values, v.reindex(index)[oos].values) for k, v in rules.items()}
    print(f"warning: {time.time() - t0:.0f}s", flush=True)

    for b in lab.BENCHMARKS:
        curves[f"Buy & hold {b}"] = data[f"bench|{b}"]
    curves["Lab's optimized pick (Tracker rules)"] = data["bench|opt_pick"]
    curves = pd.DataFrame(curves).loc[start:]
    periods = {f"{FIRST_YEAR + 2}-2018": (select_from, "2018-12-31"),
               "2019+": ("2019-01-01", None), f"{FIRST_YEAR + 2}+": (select_from, None)}
    summary = stats_table(curves, cash, periods)
    nav = (1 + curves.loc[select_from:].fillna(0)).cumprod()
    weekly = nav.iloc[::5]
    if weekly.index[-1] != nav.index[-1]:
        weekly = pd.concat([weekly, nav.iloc[[-1]]])
    hist = prob.loc[select_from:].dropna()
    return {
        "version": VERSION, "built": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        "data_through": f"{index[-1]:%Y-%m-%d}", "horizon": HORIZON, "first_year": FIRST_YEAR,
        "select_from": select_from, "seconds": round(time.time() - t0),
        "summary": summary.to_dict(orient="records"), "candidates": cand_stats,
        "picked": picks_hist,
        "curves": {"dates": [f"{d:%Y-%m-%d}" for d in weekly.index],
                   "series": {c: [round(float(v), 4) for v in weekly[c]] for c in weekly}},
        "importance": imps,
        "years": {k: v.assign(dropped=v["dropped"].map(lambda x: ", ".join(x)))
                  .to_dict(orient="records") for k, v in logs.items()},
        "warning": {"auc": rule_auc, "today": float(prob.dropna().iloc[-1]),
                    "today_date": f"{prob.dropna().index[-1]:%Y-%m-%d}",
                    "gauge": FINAL_GAUGE, "base_rate": float(crash[oos].mean()),
                    "history": {"dates": [f"{d:%Y-%m-%d}" for d in hist.index[::5]],
                                "prob": [round(float(v), 3) for v in hist.iloc[::5]]}},
        "today": today, "groups": GROUP_INFO, "live": live, "validation": checks,
    }


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else round(float(x), 6)
    if isinstance(x, np.integer):
        return int(x)
    return x


def save_results(res):
    with open(RESULTS_FILE, "w") as f:
        json.dump(clean(res), f, separators=(",", ":"))
    rows = pd.DataFrame(res["live"])
    if os.path.exists(LIVE_FILE):
        rows = pd.concat([pd.read_csv(LIVE_FILE, dtype=str), rows.astype(str)])
    rows.drop_duplicates(["date", "source"], keep="last").to_csv(LIVE_FILE, index=False)


if __name__ == "__main__":
    t0 = time.time()
    data, members = build_dataset()
    print(f"Table: {data.shape[0]} days x {data.shape[1]} columns, "
          f"{data.index[0]:%Y-%m-%d} to {data.index[-1]:%Y-%m-%d} ({time.time() - t0:.0f}s)",
          flush=True)
    if "--dump" in sys.argv:
        save_dataset(data, members)
        print("Saved", DATASET_FILE, flush=True)
    res = fit_all(data, members, fast="--fast" in sys.argv)
    save_results(res)
    print(f"Saved {RESULTS_FILE} ({res['seconds']}s)", flush=True)
