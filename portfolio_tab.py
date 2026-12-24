"""
My portfolio tab: runs the regime model and the machine-learning findings on your own
holdings instead of the model's 20 stocks.

Holdings are typed into the box and kept only in this page's link (?pf=...). Nothing is
written to the server or the GitHub repo, so the public site never stores them.

What it does
1. Prices every holding at the latest Yahoo quote (after-hours included) and keeps each
   account separate.
2. Shows which regime each holding has done best in: the getETF method on the macro quad
   calendar, and the site's own 20-stock vote.
3. Backtests each account's current mix with the model's tools: volatility sizing (the
   ML winner), a regime filter, regime-picked stocks and ML timing. Everything is
   walk-forward: each day only uses what was known by then.
4. Says what each tool says today, account by account.
"""
import json
import os
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

import lab
import ml_lab
import regime_model as rm
import site_cache

HERE = os.path.dirname(os.path.abspath(__file__))
EXTRA = ["^VIX", "^VIX3M", "^IRX", "SPY", "QQQ"]
HORIZON = 21                 # trading days ahead, same as the ML lab
COST = 0.0005                # 5 basis points per 100% traded
MIN_DAYS = 60                # days in a regime before its average is trusted
WARMUP = 252                 # regime lines start one year after the regime series does
CASH_WORDS = {"CASH", "USD", "$", "SPAXX", "SWVXX", "VMFXX"}
TICKER_RE = re.compile(r"^[\^A-Z0-9][A-Z0-9.\-=^]{0,11}$")
EXAMPLE = ("Main QQQ 10 @480\nMain NVDA 15\nMain CASH 1500\n"
           "Roth VOO 6\nRoth AVGO 2 @300")
LINES = {
    "Your mix as is": "Today's weights, always fully invested. The baseline.",
    "Volatility sizing (ML pick)": "The setup the ML lab picked for its own buckets: a linear "
        "model forecasts this mix's volatility over the next month from its last 5/20/60-day "
        "swings and the VIX, then invests 15% / forecast (never more than 100%). The rest "
        "earns T-bills.",
    "Regime filter": "Cash on days when the site's regime is one this mix has lost to "
                     "T-bills in so far (needs 60 days of that regime first).",
    "Regime-picked stocks": "Only the top half of your stocks by their average return so "
                            "far in today's regime, at your weights. Needs 3+ stocks.",
    "ML timing": "Logistic regression on the VIX, VIX/VIX3M, this mix's momentum and swings "
                 "and the regime. Fully invested when it gives better than even odds of "
                 "beating T-bills over the next month, half invested otherwise.",
    "Buy & hold QQQ": "Nasdaq-100 for comparison.",
    "Buy & hold SPY": "S&P 500 for comparison.",
}


# ----------------------------------------------------------------------------------
# Reading the box
# ----------------------------------------------------------------------------------
def _num(tok):
    try:
        return float(tok.replace(",", "").replace("$", ""))
    except ValueError:
        return None


def parse_holdings(text, default_account="My account"):
    """'Main VOO 5.2 @680' lines -> DataFrame(Account, Ticker, Shares, Dollars, Cost).
    The last number is shares ($ in front = a dollar amount); '@x' is your average cost;
    words before the ticker are the account. CASH lines are dollars."""
    rows, bad = [], []
    for raw in (text or "").replace(";", "\n").splitlines():
        line = raw.split("#")[0].replace(":", " ").replace("|", " ").replace("\t", " ").strip()
        if not line:
            continue
        toks = [t.strip(",") for t in line.split() if t.strip(",")]
        cost = None
        for i, t in enumerate(list(toks)):
            if t.startswith("@"):
                rest = t[1:] or (toks[i + 1] if i + 1 < len(toks) else "")
                cost = _num(rest)
                toks = toks[:i]
                break
        if len(toks) < 2 or _num(toks[-1]) is None:
            bad.append(raw.strip())
            continue
        amount, dollars = _num(toks[-1]), toks[-1].startswith("$")
        ticker = toks[-2].upper()
        account = " ".join(toks[:-2]) or default_account
        if ticker in CASH_WORDS:
            ticker, dollars = "CASH", True
        if not TICKER_RE.match(ticker) or amount <= 0:
            bad.append(raw.strip())
            continue
        rows.append({"Account": account, "Ticker": ticker,
                     "Shares": np.nan if dollars else amount,
                     "Dollars": amount if dollars else np.nan,
                     "Cost": np.nan if cost is None or dollars else cost})
    df = pd.DataFrame(rows, columns=["Account", "Ticker", "Shares", "Dollars", "Cost"])
    if df.empty:
        return df, bad
    df["_cs"] = df["Cost"] * df["Shares"]
    agg = df.groupby(["Account", "Ticker"], sort=False).agg(
        Shares=("Shares", lambda s: s.sum(min_count=1)),
        Dollars=("Dollars", lambda s: s.sum(min_count=1)),
        _cs=("_cs", lambda s: s.sum(min_count=1)),
        _known=("Cost", lambda s: s.notna().all()))
    agg["Cost"] = (agg["_cs"] / agg["Shares"]).where(agg["_known"])
    return agg.drop(columns=["_cs", "_known"]).reset_index(), bad


def encode(df):
    """Holdings back to one line each, joined with ';' for the page link."""
    out = []
    for r in df.itertuples():
        amt = f"${r.Dollars:.10g}" if pd.notna(r.Dollars) else f"{r.Shares:.10g}"
        cost = f" @{r.Cost:.10g}" if pd.notna(r.Cost) else ""
        out.append(f"{r.Account} {r.Ticker} {amt}{cost}")
    return ";".join(out)


# ----------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------
def _field(data, field, tickers):
    if data is None or len(data) == 0:
        return pd.DataFrame()
    if isinstance(data.columns, pd.MultiIndex):
        lvl = data.columns.get_level_values(0)
        return data[field if field in lvl else "Close"]
    df = data[[field if field in data.columns else "Close"]].copy()
    df.columns = list(tickers)[:1]
    return df


@st.cache_data(ttl=5 * 60, show_spinner="Getting the latest prices from Yahoo...")
def live_prices(tickers):
    """Latest price and its time for each ticker: 5-minute bars with pre/after-hours, then
    the last daily close for anything missing."""
    out = {}
    try:
        data = yf.download(list(tickers), period="5d", interval="5m", prepost=True,
                           auto_adjust=False, progress=False)
        close = _field(data, "Close", tickers)
        for t in tickers:
            if t in close:
                s = close[t].dropna()
                if len(s):
                    out[t] = (float(s.iloc[-1]), s.index[-1])
    except Exception:
        pass
    missing = [t for t in tickers if t not in out]
    if missing:
        try:
            data = yf.download(missing, period="10d", auto_adjust=False, progress=False)
            close = _field(data, "Close", missing)
            for t in missing:
                if t in close:
                    s = close[t].dropna()
                    if len(s):
                        out[t] = (float(s.iloc[-1]), s.index[-1])
        except Exception:
            pass
    return out


@st.cache_data(ttl=6 * 60 * 60, show_spinner="Downloading your stocks' price history...")
def load_history(tickers):
    """Adjusted closes since 2005 for your stocks plus the VIX, VIX3M, T-bill, SPY and QQQ.
    Tickers in the saved prices (price_cache.py) come from there; only the rest from Yahoo."""
    want = list(dict.fromkeys(list(tickers) + EXTRA))
    part, miss = site_cache.split(want, "2005-01-01")
    if not miss:
        return part.dropna(how="all")
    data = yf.download(miss, start="2005-01-01", auto_adjust=False, progress=False)
    adj = _field(data, "Adj Close", miss)
    close = _field(data, "Close", miss)
    for t in ("^VIX", "^VIX3M", "^IRX"):
        if t in close:
            adj[t] = close[t]
    if part is not None:
        adj = part.join(adj, how="outer")
    return adj.dropna(how="all")


def when(ts):
    ts = pd.Timestamp(ts)
    if ts.tzinfo is not None:
        return ts.tz_convert("America/Los_Angeles").strftime("%b %d, %I:%M %p PT")
    return f"close of {ts:%b %d}"


# ----------------------------------------------------------------------------------
# The model on one mix
# ----------------------------------------------------------------------------------
@st.cache_data(ttl=6 * 60 * 60, show_spinner="Running the model on this mix...")
def run_mix(weights_items, all_tickers, regime):
    """Every line in the backtest for one mix (ticker, weight pairs) plus today's readings."""
    adj = load_history(all_tickers)
    tick = [t for t, _ in weights_items if t in adj and adj[t].notna().sum() > 60]
    if not tick:
        return None
    w0 = pd.Series(dict(weights_items))[tick]
    w0 = w0 / w0.sum()
    R = adj[tick].pct_change(fill_method=None)
    index = R.index[R.notna().any(axis=1)]
    R = R.loc[index]
    W = R.notna().astype(float).mul(w0, axis=1)
    W = W.div(W.sum(axis=1), axis=0)
    cash = lab.tbill_daily(adj["^IRX"], index) if "^IRX" in adj else pd.Series(0.0, index=index)
    vix = adj["^VIX"].reindex(index).ffill()
    vr5 = (vix / adj["^VIX3M"].reindex(index).ffill()).rolling(5).mean()
    years = list(range(index[0].year + 2, index[-1].year + 1))
    reg = regime.reindex(index).ffill(limit=5) if regime is not None else \
        pd.Series(np.nan, index=index)
    prev = reg.shift(1)

    rets, sizes, starts = {}, {}, {}
    base = lab.rotation_returns(W, R, cash, None, 1, COST)
    rets["Your mix as is"], starts["Your mix as is"] = base, base.first_valid_index()

    def lv(n):
        return np.log(base.rolling(n).std() * np.sqrt(252)).replace([np.inf, -np.inf], np.nan)

    # Volatility sizing: the ML lab's winner, refit every January on this mix's history
    X = pd.DataFrame({"rv5": lv(5), "rv20": lv(20), "rv60": lv(60), "vix": np.log(vix),
                      "vr": vr5}, index=index)
    fut = np.log(base.rolling(HORIZON).std().shift(-HORIZON) * np.sqrt(252)).replace(
        [np.inf, -np.inf], np.nan)
    fc = np.exp(ml_lab.linear_walk_forward(X, fut, index, years, alpha=1.0))
    size_vol = (lab.VOL_TARGET / fc).clip(upper=1.0)
    if fc.notna().any():
        name = "Volatility sizing (ML pick)"
        rets[name] = lab.rotation_returns(W, R, cash, size_vol, 1, COST)
        sizes[name], starts[name] = size_vol, fc.first_valid_index()

    # Regime filter and regime-picked stocks (expanding averages: only the past counts)
    reg_start = reg.first_valid_index()
    pos_reg = pd.Series(np.nan, index=index)
    reg_avg = pd.DataFrame(np.nan, index=index, columns=[1, 2, 3, 4])
    score_arr = np.full((len(index), len(tick)), np.nan)
    chosen = None
    excess = base - cash
    for q in (1, 2, 3, 4):
        mask = pd.Series(np.where(prev.eq(q), 1.0, np.nan), index=index)
        e = (excess * mask)
        m, n = e.expanding().mean(), e.expanding().count()
        reg_avg[q] = m.where(n >= MIN_DAYS)
        on = reg.eq(q).values
        pos_reg[on] = np.where(n[on] < MIN_DAYS, 1.0, (m[on] > 0).astype(float))
        rm_ = R.mul(mask, axis=0)
        sm = rm_.expanding().mean().where(rm_.expanding().count() >= MIN_DAYS)
        score_arr[on] = sm.values[on]
    score = pd.DataFrame(score_arr, index=index, columns=tick)
    if reg_start is not None:
        live = index[min(index.get_indexer([reg_start])[0] + WARMUP, len(index) - 1)]
        name = "Regime filter"
        rets[name] = lab.rotation_returns(W, R, cash, pos_reg, 1, COST)
        sizes[name], starts[name] = pos_reg, live
        if len(tick) >= 3:
            chosen = score.rank(axis=1, ascending=False, pct=True).le(0.5) & score.notna()
            Wp = W.where(chosen, 0.0)
            Wp = Wp.div(Wp.sum(axis=1), axis=0)
            few = score.notna().sum(axis=1) < 2
            Wp.loc[few] = W.loc[few]
            Wp = Wp.where(Wp.notna().all(axis=1), W)
            name = "Regime-picked stocks"
            rets[name], starts[name] = lab.rotation_returns(Wp, R, cash, None, 1, COST), live

    # ML timing: logistic regression, refit every January
    feat = pd.DataFrame({"vix": np.log(vix), "vr": vr5,
                         "mom20": base.rolling(20).sum(), "mom60": base.rolling(60).sum(),
                         "mom120": base.rolling(120).sum(), "rv20": lv(20),
                         "rv_ratio": lv(20) - lv(60),
                         **{f"q{q}": reg.eq(q).astype(float).where(reg.notna())
                            for q in (1, 2, 3, 4)}}, index=index)
    fwd = (np.log1p(base).rolling(HORIZON).sum() - np.log1p(cash).rolling(HORIZON).sum()
           ).shift(-HORIZON)
    y = (fwd > 0).astype(float).where(fwd.notna())
    try:
        p = ml_lab.linear_walk_forward(feat, y, index, years, classify=True, alpha=10.0)
    except ValueError:
        p = pd.Series(np.nan, index=index)
    p5 = p.rolling(5, min_periods=1).mean().where(p.notna())
    size_ml = pd.Series(np.where(p5 >= 0.5, 1.0, 0.5), index=index).where(p5.notna())
    if p.notna().any():
        name = "ML timing"
        rets[name] = lab.rotation_returns(W, R, cash, size_ml, 1, COST)
        sizes[name], starts[name] = size_ml, p.first_valid_index()

    for b in ("QQQ", "SPY"):
        if b in adj:
            rets[f"Buy & hold {b}"] = adj[b].pct_change(fill_method=None).reindex(index)

    # Each stock's average return in each of the site's regimes (as known the day before)
    prof = {}
    for t in tick:
        g = R[t].groupby(prev).agg(["mean", "count"])
        prof[t] = {int(q): (g.loc[q, "mean"] * 252, int(g.loc[q, "count"]))
                   for q in g.index if pd.notna(q)}
    today_q = reg.dropna().iloc[-1] if reg.notna().any() else np.nan
    last = index[-1]
    today = {
        "date": last, "regime": None if pd.isna(today_q) else int(today_q),
        "vol_forecast": fc.dropna().iloc[-1] if fc.notna().any() else np.nan,
        "vol_size": size_vol.dropna().iloc[-1] if size_vol.notna().any() else np.nan,
        "regime_on": pos_reg.iloc[-1] if pd.notna(pos_reg.iloc[-1]) else np.nan,
        "regime_avg": (reg_avg[int(today_q)].iloc[-1] * 252) if pd.notna(today_q) else np.nan,
        "picks": [] if chosen is None else [t for t in tick if bool(chosen[t].iloc[-1])],
        "ml_prob": p5.dropna().iloc[-1] if p5.notna().any() else np.nan,
        "ml_size": size_ml.dropna().iloc[-1] if size_ml.notna().any() else np.nan,
        "since": {t: adj[t].first_valid_index() for t in tick},
    }
    return {"rets": pd.DataFrame(rets), "sizes": sizes, "starts": starts, "cash": cash,
            "today": today, "profile": prof, "dropped": [t for t, _ in weights_items
                                                         if t not in tick]}


# ----------------------------------------------------------------------------------
# Display helpers
# ----------------------------------------------------------------------------------
def f_pct(x, plus=False, digits=0):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    return f"{x:+.{digits}%}" if plus else f"{x:.{digits}%}"


def f_usd(x):
    return "" if pd.isna(x) else f"${x:,.2f}"


def stats_rows(res, start):
    rows = []
    for name in res["rets"]:
        r = res["rets"][name].loc[start:].dropna()
        if len(r) < 60:
            continue
        s = lab.stats(r, res["cash"])
        size = res["sizes"].get(name)
        inv = size.reindex(r.index).fillna(1.0).mean() if size is not None else 1.0
        rows.append({"Line": name, "Per year": f_pct(s["Per year"], True, 1),
                     "Volatility": f_pct(s["Volatility"], digits=1),
                     "Sharpe": f"{s['Sharpe']:.2f}", "Worst drop": f_pct(s["Worst drop"], True, 1),
                     "Avg invested": f_pct(inv)})
    return pd.DataFrame(rows)


def model_curve(start, index):
    """The ML lab's own pick (4 buckets, volatility sizing), rebased to the same start."""
    path = os.path.join(HERE, "ml_all.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        res = json.load(f)
    c = res.get("curves", {})
    s = c.get("series", {}).get("ML model (Walk-forward picks)")
    if not s:
        return None
    g = pd.Series(s, index=pd.to_datetime(c["dates"])).reindex(index, method="ffill")
    g = g.loc[start:]
    return None if g.dropna().empty else 10000 * g / g.dropna().iloc[0]


def crash_gauge():
    path = os.path.join(HERE, "ml_all.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        w = json.load(f).get("warning", {})
    return w if "today" in w else None


# ----------------------------------------------------------------------------------
# The tab
# ----------------------------------------------------------------------------------
def render(regime, regimes, colors, rank_fn, yahoo_url, yahoo_column, warnings_fn=None):
    st.markdown(
        "Type what you own and the site runs its model on **your stocks**: which regime each "
        "one likes, and what the model's tools (volatility sizing, the regime filter, "
        "regime-picked stocks, ML timing) would have done with each account's mix, tested "
        "walk-forward. Accounts stay separate so one falling can't hide behind another rising.")
    if "pf_text" not in st.session_state:
        st.session_state["pf_text"] = st.query_params.get("pf", "").replace(";", "\n")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.text_area("Your holdings, one per line: account, ticker, shares (and @ your average "
                     "cost if you want gains shown)", key="pf_text", height=230,
                     placeholder=EXAMPLE)
    with c2:
        st.markdown(
            "**How to type it**\n"
            "- `Main VOO 5.225253`: account, ticker, shares\n"
            "- `Main NVDA 26.45 @151.22`: add `@` and your average cost to see gain or loss\n"
            "- `Main CASH 2314.79`: cash in dollars\n"
            "- `Roth QQQ $900`: `$` means a dollar amount instead of shares\n"
            "- Account names can be anything (`Roth IRA` works). No account = `My account`.")
        st.button("Load an example", on_click=lambda: st.session_state.update(pf_text=EXAMPLE))
    df, bad = parse_holdings(st.session_state["pf_text"])
    canon = encode(df) if len(df) else ""
    if canon and st.query_params.get("pf") != canon:
        st.query_params["pf"] = canon
    elif not canon and "pf" in st.query_params:
        del st.query_params["pf"]
    if bad:
        st.warning("Couldn't read: " + " · ".join(f"`{b}`" for b in bad[:8]))
    if df.empty:
        st.info("Type your holdings above (or load the example) to run the model on them.")
        return
    t_bs, t_ov = st.tabs(["Buy or sell", "Accounts and backtest"])
    with t_ov:
        ctx = overview(df, regime, regimes, colors, rank_fn, yahoo_url, yahoo_column)
    with t_bs:
        buy_sell(ctx, regime, regimes, warnings_fn)


def overview(df, regime, regimes, colors, rank_fn, yahoo_url, yahoo_column):
    """Sections 1-4: the accounts, each stock's regimes, today's readings and the backtest.
    Returns what the Buy or sell tab needs (None if nothing could be priced)."""
    # ---- 1. Accounts right now ----------------------------------------------------------
    stocks = [t for t in dict.fromkeys(df["Ticker"]) if t != "CASH"]
    live = live_prices(tuple(stocks)) if stocks else {}
    df["Price"] = df["Ticker"].map(lambda t: live.get(t, (np.nan,))[0])
    df.loc[df["Ticker"] == "CASH", "Price"] = 1.0
    df["Value"] = np.where(df["Dollars"].notna(), df["Dollars"], df["Shares"] * df["Price"])
    no_px = [t for t in stocks if t not in live]
    if no_px:
        st.warning(f"No price from Yahoo for: {', '.join(no_px)}. Check the spelling; they're "
                   "left out below.")
    times = [v[1] for v in live.values()]
    ranked = rank_fn(tuple(stocks)).set_index("Ticker") if stocks else pd.DataFrame()
    best = {t: ranked.loc[t, "Bucket"] for t in stocks if "Bucket" in ranked
            and t in ranked.index and pd.notna(ranked.loc[t, "Bucket"])}

    st.subheader("1. Your accounts now")
    if times:
        st.caption(f"Latest Yahoo quote for each holding, after-hours included "
                   f"(newest: {when(max(times))}). Refreshes every 5 minutes.")
    accounts = list(dict.fromkeys(df["Account"]))
    for a in accounts:
        d = df[df["Account"] == a].copy()
        total = d["Value"].sum()
        cash_v = d.loc[d["Ticker"] == "CASH", "Value"].sum()
        c_m, c_t = st.columns([1, 4])
        c_m.metric(a, f_usd(total))
        if total:
            c_m.caption(f"Cash {f_usd(cash_v)} ({cash_v / total:.0%})")
        with c_t:
            gain = (d["Price"] - d["Cost"]) * d["Shares"]
            show = pd.DataFrame({
                "Ticker": d["Ticker"], "Shares": d["Shares"].map(lambda x: "" if pd.isna(x) else
                                         f"{x:,.6f}".rstrip("0").rstrip(".")),
                "Price": [f_usd(p) if t != "CASH" else "" for t, p in zip(d["Ticker"], d["Price"])],
                "Value": d["Value"].map(f_usd),
                "% of acct": (d["Value"] / total).map(lambda x: f_pct(x)),
                "Gain vs cost": [("" if pd.isna(g) else f"{g:+,.0f} ({g / (c * s):+.1%})")
                                 for g, c, s in zip(gain, d["Cost"], d["Shares"])],
                "Best regime": d["Ticker"].map(lambda t: "Cash" if t == "CASH"
                                               else best.get(t, "")),
            })
            st.dataframe(show, hide_index=True, width="stretch")
    st.caption(f"All accounts together: {f_usd(df['Value'].sum())}. Gain vs cost only shows "
               "where you typed an `@` cost. **Best regime** = the macro quad where the stock "
               "has the highest average daily return since 2005 or its first trading day "
               "(the getETF method from the Add tickers tab).")

    # Bucket mix per account vs the model's 25% each
    rows = []
    for a in accounts + ["All accounts"]:
        d = df if a == "All accounts" else df[df["Account"] == a]
        total = d["Value"].sum()
        mix = {r: d.loc[d["Ticker"].map(best.get) == r, "Value"].sum() / total
               for r in regimes}
        mix["Cash"] = d.loc[d["Ticker"] == "CASH", "Value"].sum() / total
        mix["Not ranked"] = max(0.0, 1 - sum(mix.values()))
        rows.append(pd.Series(mix, name=a))
    rows.append(pd.Series({**{r: 0.25 for r in regimes}, "Cash": 0.0, "Not ranked": 0.0},
                          name="Model's own pick"))
    mix_df = pd.DataFrame(rows)
    fig = go.Figure([go.Bar(y=mix_df.index, x=mix_df[c], name=c, orientation="h",
                            marker_color=colors.get(c, "#c7c7c7" if c == "Cash" else "#e0e0e0"),
                            text=[f_pct(v) if v >= 0.04 else "" for v in mix_df[c]],
                            textposition="inside")
                     for c in mix_df.columns if mix_df[c].sum() > 0])
    fig.update_layout(barmode="stack", height=90 + 45 * len(mix_df), xaxis_tickformat=".0%",
                      title="How each account splits across the four regime buckets",
                      legend=dict(orientation="h", y=-0.25), margin=dict(t=40, l=10))
    st.plotly_chart(fig, width="stretch")

    # ---- 2. Which regime each stock likes ----------------------------------------------
    stocks_priced = [t for t in stocks if t in live]
    if not stocks_priced:
        return
    all_t = tuple(sorted(stocks_priced))
    value_by = {a: df[(df["Account"] == a) & df["Ticker"].isin(stocks_priced)]
                .groupby("Ticker")["Value"].sum() for a in accounts}
    value_by["All accounts"] = df[df["Ticker"].isin(stocks_priced)].groupby("Ticker")["Value"].sum()
    value_by = {a: v[v > 0] for a, v in value_by.items() if v.sum() > 0}
    runs = {a: run_mix(tuple(sorted((t, float(x)) for t, x in v.items())), all_t, regime)
            for a, v in value_by.items()}
    runs = {a: r for a, r in runs.items() if r is not None}
    if not runs:
        st.warning("Not enough price history for these tickers.")
        return
    any_run = runs.get("All accounts") or next(iter(runs.values()))
    today_q = any_run["today"]["regime"]
    ctx = {"df": df, "accounts": accounts, "value_by": value_by, "runs": runs, "all_t": all_t,
           "today_q": today_q}
    st.subheader("2. Which regime each of your stocks likes")
    if today_q:
        st.caption(f"The site's regime today: **{regimes[today_q - 1]}**. Yearly return of "
                   "each stock on days in each regime of the 20-stock vote (the regime as of the "
                   "day before), since the sidebar start date. Days in brackets.")
    prof_rows = []
    for t in stocks_priced:
        p = runs["All accounts"]["profile"].get(t, {}) if "All accounts" in runs else {}
        row = {"Ticker": yahoo_url(t), "Best regime (since 2005)": best.get(t, "")}
        for q, r in enumerate(regimes, 1):
            v = p.get(q)
            row[r + (" ◀ today" if q == today_q else "")] = \
                "" if not v else f"{v[0]:+.0%} ({v[1]})"
        since = any_run["today"]["since"].get(t)
        row["Data since"] = "" if since is None else f"{since:%Y-%m-%d}"
        prof_rows.append(row)
    st.dataframe(pd.DataFrame(prof_rows), hide_index=True, width="stretch",
                 column_config={"Ticker": yahoo_column("Ticker")})

    # ---- 3. What the model says today, account by account -------------------------------
    st.subheader("3. What the model's tools say today")
    gauge = crash_gauge()
    if gauge:
        st.metric("Crash gauge (market-wide, from the ML lab)",
                  f"{gauge['today']:.0%}",
                  f"{gauge['today'] - gauge['base_rate']:+.0%} vs normal "
                  f"({gauge['base_rate']:.0%})", delta_color="inverse",
                  help="Chance that QQQ falls 5% or more at some point in the next month, from "
                       "the logistic model on 7 inputs. Same for every account.")
    trows = []
    for a, r in runs.items():
        t = r["today"]
        d = df if a == "All accounts" else df[df["Account"] == a]
        total, cash_v = d["Value"].sum(), d.loc[d["Ticker"] == "CASH", "Value"].sum()
        stock_v = total - cash_v
        vs = t["vol_size"]
        trows.append({
            "Account": a, "Stocks": f_usd(stock_v), "Cash": f_usd(cash_v),
            "You're invested": f_pct(stock_v / total) if total else "",
            "Volatility forecast": f_pct(t["vol_forecast"], digits=1),
            "Volatility sizing says": "" if pd.isna(vs) else f"{vs:.0%} invested",
            "Regime filter": "" if pd.isna(t["regime_on"]) else
            ("In" if t["regime_on"] else "Out (cash)") +
            ("" if pd.isna(t["regime_avg"]) else f", {t['regime_avg']:+.0%}/yr vs T-bills in "
             "this regime so far"),
            "ML timing": "" if pd.isna(t["ml_prob"]) else
            f"{t['ml_prob']:.0%} chance of beating T-bills → {t['ml_size']:.0%} invested",
            "Regime-picked stocks": ", ".join(t["picks"]) if t["picks"] else
            "needs 3+ stocks" if len(value_by[a]) < 3 else "",
        })
    st.dataframe(pd.DataFrame(trows), hide_index=True, width="stretch")
    st.caption("**Volatility sizing** invests 15% ÷ the forecast of this mix's swings over the "
               "next month, so a mix forecast to swing 30% a year gets 50%. **You're invested** "
               "is stocks ÷ (stocks + cash) in that account right now. **Regime filter** is In "
               "when this mix has beaten T-bills on past days in today's regime. **Regime-picked "
               "stocks** are the top half of the account's stocks in today's regime so far.")

    # ---- 4. Backtest -------------------------------------------------------------------
    st.subheader("4. What the model's tools would have done with each account")
    pick = st.selectbox("Account", list(runs), key="pf_account")
    res = runs[pick]
    start = max(res["starts"].values())
    st.caption(f"Today's weights in **{pick}** held back in time, rebalanced daily. "
               f"{start:%b %d, %Y} to {res['rets'].index[-1]:%b %d, %Y} "
               f"({len(res['rets'].loc[start:]) / 252:.1f} years): the first day every line "
               "has its model trained. Trades happen the day after each signal, 5 basis points "
               "per trade; uninvested money earns T-bills.")
    if res["dropped"]:
        st.caption(f"Not enough history for {', '.join(res['dropped'])}, so it's left out.")
    late = {t: s for t, s in res["today"]["since"].items() if s > start}
    if late:
        st.caption("Started trading inside the test, so it only counts from then (its weight "
                   "goes to the others before): " +
                   ", ".join(f"{t} ({s:%b %Y})" for t, s in late.items()))
    st.dataframe(stats_rows(res, start), hide_index=True, width="stretch")
    rets = res["rets"].loc[start:].fillna(0)
    growth = 10000 * (1 + rets).cumprod()
    fig_g = go.Figure([go.Scatter(x=growth.index, y=growth[k], name=k,
                                  line=dict(width=2.2 if k == "Your mix as is" else 1.3,
                                            dash="dot" if k.startswith("Buy & hold") else None))
                       for k in growth])
    mc = model_curve(start, growth.index)
    if mc is not None:
        fig_g.add_trace(go.Scatter(x=mc.index, y=mc, name="Model's own pick (its 4 buckets)",
                                   line=dict(width=1.3, dash="dash", color="#555")))
    fig_g.update_layout(height=430, title=f"Growth of $10,000: {pick}", yaxis_type="log",
                        hovermode="x unified", legend=dict(orientation="h", y=-0.15),
                        margin=dict(t=40))
    st.plotly_chart(fig_g, width="stretch")
    dd = growth / growth.cummax() - 1
    keep = [k for k in dd if not k.startswith("Buy & hold")]
    fig_d = go.Figure([go.Scatter(x=dd.index, y=dd[k], name=k, line=dict(width=1.2))
                       for k in keep])
    fig_d.update_layout(height=260, title="Drops from the last high", yaxis_tickformat=".0%",
                        hovermode="x unified", legend=dict(orientation="h", y=-0.3),
                        margin=dict(t=40))
    st.plotly_chart(fig_d, width="stretch")
    with st.expander("What each line is"):
        for k in res["rets"]:
            st.markdown(f"- **{k}**: {LINES.get(k, '')}")
        st.markdown("- **Model's own pick**: the ML lab's portfolio (its 4 buckets equally, "
                    "volatility sizing), from Lab section 6. Weekly points.")
    longer = [k for k in ("Your mix as is", "Volatility sizing (ML pick)", "ML timing",
                          "Buy & hold QQQ", "Buy & hold SPY") if k in res["rets"]]
    long_start = max(res["starts"][k] for k in longer if k in res["starts"])
    if long_start < start:
        with st.expander(f"Longer test without the regime lines (since {long_start:%Y})"):
            sub = {**res, "rets": res["rets"][longer]}
            st.dataframe(stats_rows(sub, long_start), hide_index=True, width="stretch")
            st.caption("The regime lines need the site's regime series, which starts at the "
                       "sidebar start date. Before a stock existed, its weight goes to the "
                       "others, so the early years are mostly your older holdings.")
    st.info("**How to read it.** These are your current weights carried back in time: a test "
            "of the mix, not of what you actually owned. Sharpe is return above T-bills per "
            "unit of swing; worst drop is the biggest fall from a high. A line only beats "
            "**Your mix as is** if it does so over the whole test, not just in one crash.")
    return ctx


# ----------------------------------------------------------------------------------
# Buy or sell: three checks per stock, combined into one call
# ----------------------------------------------------------------------------------
CALL_COLORS = {"Buy": "#2ca02c", "Hold": "#8c8c8c", "Sell": "#d62728"}
WARN_SELL, WARN_BUY = 0.6, 0.4     # same cut-offs as the Warning signals tab's overall read


def word(x):
    return "" if pd.isna(x) else "Buy" if x > 0 else "Sell" if x < 0 else "No opinion"


def gauge_history():
    """The ML lab's weekly crash-gauge readings (walk-forward), as a date-indexed series."""
    path = os.path.join(HERE, "ml_all.json")
    if not os.path.exists(path):
        return pd.Series(dtype=float)
    with open(path) as f:
        h = json.load(f).get("warning", {}).get("history", {})
    if not h.get("dates"):
        return pd.Series(dtype=float)
    return pd.Series(h["prob"], index=pd.to_datetime(h["dates"]), dtype=float)


def warning_share(warnings_fn):
    """Share of the Warning signals tab's signals that are flashing each day."""
    if warnings_fn is None:
        return pd.Series(dtype=float)
    try:
        sigs = warnings_fn()
    except Exception:
        return pd.Series(dtype=float)
    flags = pd.DataFrame({n: s["warning"] for n, s in sigs.items()})
    if flags.empty:
        return pd.Series(dtype=float)
    return flags.sum(axis=1, min_count=1) / flags.notna().sum(axis=1).replace(0, np.nan)


@st.cache_data(ttl=6 * 60 * 60, show_spinner="Scoring each stock...")
def score_stocks(all_tickers, regime, warn_share):
    """Every day's three checks and the call for each stock, plus the market check.
    Each check only uses what was known at that day's close."""
    adj = load_history(all_tickers)
    index = adj.index
    cash = lab.tbill_daily(adj["^IRX"], index) if "^IRX" in adj else pd.Series(0.0, index=index)
    reg = regime.reindex(index).ffill(limit=5) if regime is not None else \
        pd.Series(np.nan, index=index)
    prev = reg.shift(1)

    # Market check: crash gauge vs its usual level so far, plus the share of warnings on
    g = gauge_history()
    gauge = g.reindex(index, method="ffill").shift(1) if len(g) else pd.Series(np.nan, index=index)
    normal = gauge.expanding(min_periods=130).median()
    g_pt = pd.Series(np.where(gauge > normal, -1.0, 1.0), index=index).where(
        gauge.notna() & normal.notna(), 0.0)
    w = warn_share.reindex(index).ffill(limit=5) if len(warn_share) else \
        pd.Series(np.nan, index=index)
    w_pt = pd.Series(np.where(w >= WARN_SELL, -1.0, np.where(w < WARN_BUY, 1.0, 0.0)),
                     index=index).where(w.notna(), 0.0)
    market = pd.DataFrame({"gauge": gauge, "normal": normal, "warn": w, "g_pt": g_pt,
                           "w_pt": w_pt, "m_pt": np.sign(g_pt + w_pt)})

    vix = adj["^VIX"]
    parts = {}
    for t in all_tickers:
        if t not in adj or adj[t].notna().sum() < 60:
            continue
        close = adj[t].dropna()
        vote = rm.stock_signals(close, vix.reindex(close.index).ffill())["vote"].reindex(index)
        v_pt = (vote * 2 - 1).fillna(0.0)
        ex = adj[t].pct_change(fill_method=None) - cash
        fit = pd.Series(np.nan, index=index)
        days = pd.Series(np.nan, index=index)
        for q in (1, 2, 3, 4):
            mask = pd.Series(np.where(prev.eq(q), 1.0, np.nan), index=index)
            e = ex * mask
            on = reg.eq(q)
            fit[on] = (e.expanding().mean() * 252)[on]
            days[on] = e.expanding().count()[on]
        fit = fit.where(days >= MIN_DAYS)
        f_pt = np.sign(fit).fillna(0.0)
        score = v_pt + f_pt + market["m_pt"]
        has = adj[t].notna()
        call = pd.Series(np.where(score > 0, "Buy", np.where(score < 0, "Sell", "Hold")),
                         index=index).where(has)
        pos = pd.Series(np.where(score > 0, 1.0, np.where(score < 0, 0.0, np.nan)),
                        index=index).ffill().fillna(1.0).where(has)
        parts[t] = pd.DataFrame({"vote": vote, "v_pt": v_pt, "fit": fit, "f_pt": f_pt,
                                 "score": score, "call": call, "pos": pos})
    reg_start = reg.first_valid_index()
    live = None if reg_start is None else \
        index[min(index.get_indexer([reg_start])[0] + WARMUP, len(index) - 1)]
    return parts, market, cash, live


def follow_returns(pos, r, cash):
    """One stock: in on Buy, T-bills on Sell, no change on Hold, traded the day after."""
    held = pos.shift(1)
    return (held * r.fillna(0) + (1 - held) * cash - held.diff().abs().fillna(0) * COST
            ).where(held.notna())


def follow_account(weights_items, all_tickers, parts, cash):
    """An account at your weights, where a Sell moves that stock's share to T-bills."""
    adj = load_history(all_tickers)
    tick = [t for t, _ in weights_items if t in parts]
    if not tick:
        return None, None
    w0 = pd.Series(dict(weights_items))[tick]
    w0 = w0 / w0.sum()
    R = adj[tick].pct_change(fill_method=None)
    W = R.notna().astype(float).mul(w0, axis=1)
    W = W.div(W.sum(axis=1), axis=0)
    E = (W * pd.DataFrame({t: parts[t]["pos"] for t in tick}).fillna(0.0)).shift(1)
    inv = E.sum(axis=1, min_count=1)
    ret = (E * R.fillna(0)).sum(axis=1, min_count=1) + (1 - inv) * cash \
        - E.diff().abs().sum(axis=1).fillna(0) * COST
    return ret.where(inv.notna()), inv


def per_year(s):
    if pd.isna(s["Per year"]):
        return ""
    return f"{s['Per year']:+.1%}/yr, worst drop {s['Worst drop']:.0%}"


def buy_sell(ctx, regime, regimes, warnings_fn):
    if not ctx:
        st.info("Type holdings Yahoo can price to get a call for each stock.")
        return
    share = warning_share(warnings_fn)
    parts, market, cash, live = score_stocks(ctx["all_t"], regime, share)
    if not parts:
        st.warning("Not enough price history to score these stocks.")
        return
    adj = load_history(ctx["all_t"])
    today_q = ctx["today_q"]
    reg_name = regimes[today_q - 1] if today_q else "today's regime"
    st.markdown(
        "Each stock gets three checks, and each check says **Buy** (+1), **Sell** (−1) or has no "
        "opinion (0). More buys than sells = **Buy**, more sells = **Sell**, a tie = **Hold**.")
    with st.expander("The three checks"):
        st.markdown(
            "1. **Stock trend**: the model's own rule for one stock. Buy when MACD and RSI are "
            "both positive; it switches to the short-window versions when the VIX says the "
            "market is stressed. It's the same rule each of the 20 voting stocks uses.\n"
            "2. **Regime fit**: has this stock beaten T-bills on past days in today's regime? "
            "Only days before today count, and it needs 60 days of that regime first.\n"
            "3. **Market**: the crash gauge against its usual level (above = Sell, below = Buy) "
            f"plus the Warning signals tab ({WARN_SELL:.0%} or more of the signals on = Sell, "
            f"under {WARN_BUY:.0%} = Buy). The two add up to one vote, the same for every "
            "stock. The warning signals use the sidebar's ratio lookback.")
    m = market.iloc[-1]
    bits = []
    if pd.notna(m["gauge"]) and pd.notna(m["normal"]):
        bits.append(f"crash gauge {m['gauge']:.0%} vs its usual {m['normal']:.0%} "
                    f"({word(m['g_pt'])})")
    if pd.notna(m["warn"]):
        bits.append(f"{m['warn']:.0%} of warning signals on ({word(m['w_pt'])})")
    st.markdown(f"**Market check today: {word(m['m_pt'])}**" +
                (" · " + " · ".join(bits) if bits else ""))

    def paint(v):
        return f"color: {CALL_COLORS[v]}" if v in CALL_COLORS else ""

    for a, v in ctx["value_by"].items():
        if a == "All accounts":
            continue
        rows = []
        for tkr in v.sort_values(ascending=False).index:
            p = parts.get(tkr)
            if p is None or p["call"].notna().sum() == 0:
                continue
            calls = p["call"].dropna()
            row = p.loc[calls.index[-1]]
            other = calls[calls != calls.iloc[-1]]
            since = calls.index[calls.index > other.index[-1]][0] if len(other) else calls.index[0]
            rows.append({
                "Ticker": tkr, "Call": row["call"], "Stock trend": word(row["v_pt"]),
                "Regime fit": word(row["f_pt"]) + ("" if pd.isna(row["fit"]) else
                                                    f" ({row['fit']:+.0%}/yr vs T-bills)"),
                "Market": word(market.loc[row.name, "m_pt"]),
                "Score": f"{row['score']:+.0f}", "Call since": f"{since:%b %d, %Y}",
                "% of account's stocks": f_pct(v[tkr] / v.sum())})
        if not rows:
            continue
        st.markdown(f"**{a}**")
        r = ctx["runs"].get(a)
        if r is not None and pd.notna(r["today"]["vol_size"]):
            d = ctx["df"][ctx["df"]["Account"] == a]
            total = d["Value"].sum()
            stock_v = total - d.loc[d["Ticker"] == "CASH", "Value"].sum()
            st.caption(f"How much: volatility sizing would keep {r['today']['vol_size']:.0%} of "
                       f"this account in stocks; right now it's {stock_v / total:.0%}.")
        st.dataframe(pd.DataFrame(rows).style.map(paint, subset=["Call"]), hide_index=True,
                     width="stretch")
    st.caption(f"Regime fit is the stock's yearly return above T-bills on past {reg_name} days. "
               "Call since = the first day of the current call.")

    # ---- Track record --------------------------------------------------------------------
    if live is None:
        return
    st.subheader("Track record of the calls")
    last = adj.index[-1]
    st.caption(f"{live:%b %d, %Y} to {last:%b %d, %Y}, starting one year after the regime "
               "series does. Following the calls = in on Buy, out to T-bills on Sell, no change "
               "on Hold, trading the day after each call at 5 basis points.")
    rows = []
    for tkr, p in parts.items():
        r = adj[tkr].pct_change(fill_method=None)
        fwd = adj[tkr].shift(-20) / adj[tkr] - 1
        sub = pd.DataFrame({"call": p["call"], "fwd": fwd}).loc[live:].dropna()
        g = sub.groupby("call")["fwd"].agg(["mean", "count"])
        n = g["count"].sum()
        held = p["pos"].loc[live:]
        row = {"Ticker": tkr}
        for c in ("Buy", "Hold", "Sell"):
            row[f"Next 20 days after {c}"] = "" if c not in g.index else \
                f"{g.loc[c, 'mean']:+.1%} ({g.loc[c, 'count'] / n:.0%} of days)"
        row["Following the calls"] = per_year(lab.stats(follow_returns(p["pos"], r, cash)
                                                        .loc[live:], cash))
        row["Just holding"] = per_year(lab.stats(r.loc[live:], cash))
        row["Trades per year"] = f"{held.diff().abs().sum() / max(len(held.dropna()) / 252, 0.1):.0f}"
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    rows = []
    for a, v in ctx["value_by"].items():
        items = tuple(sorted((t, float(x)) for t, x in v.items()))
        ret, inv = follow_account(items, ctx["all_t"], parts, cash)
        if ret is None or a not in ctx["runs"]:
            continue
        base = ctx["runs"][a]["rets"]["Your mix as is"]
        s0 = max(live, ret.first_valid_index(), base.first_valid_index())
        sf, sb = lab.stats(ret.loc[s0:], cash), lab.stats(base.loc[s0:], cash)
        rows.append({"Account": a, "Following the calls": per_year(sf),
                     "Sharpe (calls)": "" if pd.isna(sf["Sharpe"]) else f"{sf['Sharpe']:.2f}",
                     "Avg in stocks": f_pct(inv.loc[s0:].mean()),
                     "Your mix as is": per_year(sb),
                     "Sharpe (as is)": "" if pd.isna(sb["Sharpe"]) else f"{sb['Sharpe']:.2f}"})
    if rows:
        st.markdown("**Each account following the calls** (your weights; a Sell moves that "
                    "stock's share to T-bills until the next Buy)")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    pick = st.selectbox("See where the calls changed", list(parts), key="bs_pick")
    p, px_ = parts[pick].loc[live:], adj[pick].loc[live:].dropna()
    fig = go.Figure(go.Scatter(x=px_.index, y=px_, name=pick, line=dict(color="#999", width=1.3)))
    change = p["call"].ne(p["call"].shift()) & p["call"].notna()
    for c, sym in (("Buy", "triangle-up"), ("Sell", "triangle-down"), ("Hold", "circle")):
        pts = p.index[change & p["call"].eq(c)]
        fig.add_trace(go.Scatter(x=pts, y=px_.reindex(pts), mode="markers", name=c,
                                 marker=dict(color=CALL_COLORS[c], symbol=sym,
                                             size=6 if c == "Hold" else 9)))
    fig.update_layout(height=380, title=f"{pick}: each marker is a new call", hovermode="closest",
                      legend=dict(orientation="h", y=-0.15), margin=dict(t=40))
    st.plotly_chart(fig, width="stretch")
    st.info("**How to read it.** A call is only worth following if the stock did better in the "
            "20 days after Buy than after Sell, and following the calls beat just holding over "
            "the whole test, not just in one crash. Many trades per year means the call flips "
            "often, mostly because of the stock-trend check.")
