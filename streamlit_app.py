"""
Bottoms-Up Regime Segmentation: interactive web app
===================================================

Same model as regime_model.py, as a website built with Streamlit. This file builds the page:
the sidebar settings, the prices and regimes every tab shares, and the tabs. Each tab's code
is in its own file:

    Start here       start_tab.py
    Regime model     model_tab.py (+ ml_tab.py and cboe_tab.py for the boxes on top)
    My portfolio     portfolio_tab.py
    Warning signals  signals_tab.py, cboe_tab.py; Options levels: options_tab.py
    Macro            macro_tab.py
    Add tickers      add_tab.py
    Backtest         backtest_tab.py; Lab: lab_tab.py (+ ml_tab.py)
    Tracker          tracker_tab.py

Shared pieces: app_settings.py (default buckets, signals), app_calc.py (the math),
app_data.py (loading prices, cached) and app_ui.py (formatting, links, bucket buttons).

Run it on your computer:     streamlit run streamlit_app.py
Put it online for free:      push this file + requirements.txt to GitHub, then deploy
                             it on Streamlit Community Cloud (share.streamlit.io).
                             Every time you push a change to GitHub, the site updates.

Prices come from the file the daily job saves after each close, or from Yahoo Finance.
Run the tests with:          pytest
"""
import importlib
import sys
from types import SimpleNamespace

# The repo's own modules, each after the ones it imports
APP_MODULES = ("data_sources", "lab", "regime_model", "macro_lab", "options_lab", "cboe",
               "price_cache", "site_cache", "ml_lab", "app_settings", "app_calc", "app_data",
               "app_ui", "cboe_tab", "macro_tab", "ml_tab", "options_tab", "portfolio_tab",
               "start_tab", "model_tab", "add_tab", "backtest_tab", "lab_tab", "tracker_tab",
               "signals_tab")


def reload_changed_modules():
    """Streamlit Cloud reruns this file after a git pull but keeps the repo's other .py files
    in memory, so edits to them wouldn't show up. Reload any whose file changed, and every
    module after it in APP_MODULES, since those may hold names imported from it."""
    changed = False
    for name in APP_MODULES:
        mod = sys.modules.get(name)
        try:
            with open(mod.__file__, "rb") as f:
                h = hash(f.read())
        except (AttributeError, OSError):
            continue
        if changed or getattr(mod, "_src_hash", h) != h:
            importlib.reload(mod)
            changed = True
        mod._src_hash = h


reload_changed_modules()      # before the imports below, so they pick up the new code

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import add_tab  # noqa: E402
import backtest_tab  # noqa: E402
import lab_tab  # noqa: E402
import macro_tab  # noqa: E402
import model_tab  # noqa: E402
import options_tab  # noqa: E402
import portfolio_tab  # noqa: E402
import signals_tab  # noqa: E402
import site_cache  # noqa: E402
import start_tab  # noqa: E402
import tracker_tab  # noqa: E402
from app_calc import lag_verdict  # noqa: E402
from app_data import cached_lead_lag as lead_lag  # noqa: E402
from app_data import (load_asset, load_macro_inputs, load_prices, rank_tickers,  # noqa: E402
                      regimes, signal_flags)
from app_settings import (COLORS, DEFAULT_BUCKETS, DEFAULT_OUTSIDE, DEFAULT_START,  # noqa: E402
                          REGIMES, SIGNALS)
from app_ui import (add_compare, dataframe_pinned, drop_bucket_params, parse_tickers,  # noqa: E402
                    reset_buckets, yahoo_column, yahoo_url)

reload_changed_modules()      # notes the version of any module imported for the first time


# ----------------------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------------------
st.set_page_config(page_title="Bottoms-Up Regime Segmentation", layout="wide")
st.markdown("""<style>
@media (max-width: 640px) {
  .block-container, [data-testid="stMainBlockContainer"] {
    padding-left: 0.75rem !important; padding-right: 0.75rem !important;
    padding-top: 2.75rem !important; }
  h1 { font-size: 1.55rem !important; }
  h2 { font-size: 1.3rem !important; }
  h3 { font-size: 1.12rem !important; }
  [data-testid="stMetricValue"] { font-size: 1.5rem !important; }
  .modebar-container { display: none !important; }
}
</style>""", unsafe_allow_html=True)


# Every table keeps its first column in view when you scroll sideways (handy on phones)
if not hasattr(st, "_plain_dataframe"):
    st._plain_dataframe = st.dataframe
st.dataframe = dataframe_pinned
st.title("Bottoms-Up Regime Segmentation")

# Buckets come from the page link (?q1=...&q2=...) if it has them, otherwise the defaults.
# That way changes stick when you reload, and you can bookmark or share the link.
default_buckets, default_outside = DEFAULT_BUCKETS, DEFAULT_OUTSIDE
if "buckets_ready" not in st.session_state:
    qp = st.query_params
    for i, r in enumerate(REGIMES):
        st.session_state[f"bucket_{r}"] = ", ".join(
            parse_tickers(qp.get(f"q{i + 1}", "")) or default_buckets[r])
    st.session_state["outside_text"] = ", ".join(
        parse_tickers(qp.get("out", "")) or default_outside)
    st.session_state["buckets_ready"] = True

with st.sidebar:
    st.header("Settings")
    start = st.date_input("Start date", pd.Timestamp(DEFAULT_START), key="start")
    smooth_days = st.slider("Smoothing (days)", 5, 40, 19,
                            help="The spreadsheet uses a 19-day average of the raw votes.")
    st.subheader("Buckets")
    buckets = {}
    for r in REGIMES:
        st.text_input(r, key=f"bucket_{r}")
        buckets[r] = parse_tickers(st.session_state[f"bucket_{r}"])
    st.text_input("Outside assets", key="outside_text",
                  help="Tickers to compare the model against. Any Yahoo Finance symbol works. "
                       "You can also type a new one straight into a Compare against box.")
    outside_assets = parse_tickers(st.session_state["outside_text"])
    st.button("Reset buckets to defaults", on_click=reset_buckets)
    st.subheader("Warning signals")
    lookback = st.slider("Ratio lookback (days)", 20, 130, 65,
                         help="A ratio signal warns when the ratio is lower than it was this many "
                              "trading days ago. 65 days is about 13 weeks.")
    chosen = st.multiselect("Signals to include", list(SIGNALS), default=list(SIGNALS))
    if st.button("Refresh data"):
        st.cache_data.clear()

# Keep the page link in step with the buckets, so a reload or bookmark keeps them
user_buckets = {r: list(buckets[r]) for r in REGIMES}
link_params = {f"q{i + 1}": ",".join(buckets[r]) for i, r in enumerate(REGIMES)}
link_params["out"] = ",".join(outside_assets)
if all(buckets[r] == default_buckets[r] for r in REGIMES) and outside_assets == default_outside:
    drop_bucket_params()
elif {k: st.query_params.get(k) for k in link_params} != link_params:
    for k, v in link_params.items():
        st.query_params[k] = v

stocks = sorted({t for names in buckets.values() for t in names})
if any(len(buckets[r]) == 0 for r in REGIMES):
    st.error("Every bucket needs at least one ticker.")
    st.stop()

prices_all, vix = load_prices(tuple(stocks), str(start))
outside_data = {t: load_asset(t, str(start)) for t in outside_assets}

# Tickers Yahoo didn't return
missing = [t for t in stocks if t not in prices_all.columns or prices_all[t].isna().all()]
missing += [t for t in outside_assets if outside_data[t].empty]
if missing:
    st.warning(f"No data from Yahoo for: {', '.join(missing)}. Check the ticker spelling.")
buckets = {r: [t for t in names if t not in missing] for r, names in buckets.items()}
outside_assets = [t for t in outside_assets if t not in missing]
if any(len(buckets[r]) == 0 for r in REGIMES):
    st.error("A bucket has no tickers with data. Fix the tickers in the sidebar.")
    st.stop()

stocks = sorted({t for names in buckets.values() for t in names})
prices = prices_all[stocks].dropna(how="all")
outside = pd.DataFrame({t: outside_data[t] for t in outside_assets}, index=prices.index)
bucket_items = tuple((r, tuple(buckets[r])) for r in REGIMES)
votes, raw, score, winner_num = regimes(prices, vix.reindex(prices.index), bucket_items,
                                        smooth_days)
last = winner_num.last_valid_index()
st.caption(f"Data through {last.date()} · Yahoo Finance · " +
           ("saved after each market close" if site_cache.saved_prices() is not None
            else "refreshes every 6 hours"))
if st.session_state.get("compare_error"):
    st.warning(f"No data from Yahoo for {st.session_state.pop('compare_error')}. "
               "Check the spelling (indexes start with ^, like ^GSPC; crypto looks like BTC-USD).")


def compare_box(label, key):
    """Pick a saved outside asset or type any ticker. Returns (ticker, its prices)."""
    t = st.selectbox(label, outside_assets, index=0 if outside_assets else None, key=key,
                     accept_new_options=True, on_change=add_compare, args=(key,),
                     placeholder="Type any ticker, e.g. SPY",
                     help="Pick one from the list or type any Yahoo Finance symbol: a stock, an "
                          "ETF, an index like ^GSPC, or crypto like BTC-USD. New tickers are "
                          "added to Outside assets in the sidebar.")
    if not t:
        return None, None
    px = outside[t] if t in outside else load_asset(t, str(start)).reindex(prices.index)
    if px.dropna().empty:
        st.warning(f"No data from Yahoo for {t}.")
        return None, None
    st.caption(f"[Open {t} on Yahoo Finance ↗]({yahoo_url(t)})")
    return t, px


# Everything the tabs need from the page; each tab module's render() takes it as `ctx`
ctx = SimpleNamespace(
    buckets=buckets, user_buckets=user_buckets, stocks=stocks, prices=prices, vix=vix,
    outside=outside, outside_assets=outside_assets, votes=votes, raw=raw, score=score,
    winner_num=winner_num, last=last, start=start, smooth_days=smooth_days, lookback=lookback,
    chosen=chosen, compare_box=compare_box)

# Lazy tabs: only the open tab runs, and the URL remembers it (?tab=Backtest&bt=Lab).
# Old links to the Lab and Options tabs still work: they open those sub-tabs.
OLD_TABS = {"Lab": ("Backtest", "bt", "Lab"), "Options": ("Warning signals", "ws", "Options levels")}
old_tab = OLD_TABS.get(st.query_params.get("tab"))
(tab_start, tab_model, tab_pf, tab_signals, tab_macro, tab_add, tab_bt, tab_track) = st.tabs(
    ["Start here", "Regime model", "My portfolio", "Warning signals", "Macro", "Add tickers",
     "Backtest", "Tracker"],
    key="tab", bind="query-params", default=old_tab[0] if old_tab else None)
with tab_bt:
    if tab_bt.open:
        sub_bt, sub_lab = st.tabs(["Backtest", "Lab"], key="bt", bind="query-params",
                                  default=old_tab[2] if old_tab and old_tab[1] == "bt" else None)
    else:
        sub_bt = sub_lab = None
with tab_signals:
    if tab_signals.open:
        sub_sig, sub_opt = st.tabs(["Signals", "Options levels"], key="ws", bind="query-params",
                                   default=old_tab[2] if old_tab and old_tab[1] == "ws" else None)
    else:
        sub_sig = sub_opt = None
NO_TAB = st.container()      # stand-in for a sub-tab that isn't shown this run


def sub_open(t):
    return t is not None and t.open


# ==================================================================================
# Start here: today's regime, what the model does, what testing found, live record
# ==================================================================================
with tab_start:
    if tab_start.open:
        qqq_px = outside["QQQ"] if "QQQ" in outside else \
            load_asset("QQQ", str(start)).reindex(prices.index)
        risk_on = winner_num.isin([1, 2]).astype(float).where(winner_num.notna())
        lag_best, lag_txt = (lag_verdict(lead_lag(risk_on, qqq_px)) if qqq_px.notna().any()
                             else (0, "Not available"))
        # the saved calls use the default buckets, so grade them on those stocks
        group_px, _ = load_prices(tuple(sorted({t for names in DEFAULT_BUCKETS.values()
                                                for t in names})), str(DEFAULT_START))
        start_tab.render(winner_num, score, REGIMES, COLORS, smooth_days,
                         -lag_best if lag_best < -2 else None, lag_txt, qqq_px=qqq_px,
                         group_px=group_px, groups=DEFAULT_BUCKETS)

# ==================================================================================
# Regime model: today's votes, the regime chart, the lag test (model_tab.py)
# ==================================================================================
with tab_model:
    if tab_model.open:
        model_tab.render(ctx)

# ==================================================================================
# My portfolio (portfolio_tab.py): the model run on your own holdings, kept only in the page link
# ==================================================================================
with tab_pf:
    if tab_pf.open:
        portfolio_tab.render(winner_num, REGIMES, COLORS, rank_tickers, yahoo_url, yahoo_column,
                             warnings_fn=lambda: signal_flags(list(SIGNALS), lookback, prices.index,
                                                              start))

# ==================================================================================
# Add tickers: rank tickers by quad and add them to the buckets (add_tab.py)
# ==================================================================================
with tab_add:
    if tab_add.open:
        add_tab.render(ctx)

# ==================================================================================
# Backtest: does the model work, and would trading on it have paid? (backtest_tab.py)
# ==================================================================================
with sub_bt or NO_TAB:
    if sub_open(sub_bt):
        backtest_tab.render(ctx)

# ==================================================================================
# Lab: expirations, gamma, GDP/CPI quad, optimizer, machine learning (lab_tab.py)
# ==================================================================================
with sub_lab or NO_TAB:
    if sub_open(sub_lab):
        lab_tab.render(ctx)

# ==================================================================================
# Options: dealer gamma, levels, volatility (options_tab.py; runs as its own fragment)
# ==================================================================================
with sub_opt or NO_TAB:
    if sub_open(sub_opt):
        options_tab.render(yahoo_url)

# ==================================================================================
# Tracker: paper trading from Nov 30, 2026, and the daily alerts (tracker_tab.py)
# ==================================================================================
with tab_track:
    if tab_track.open:
        tracker_tab.render(ctx)

# ==================================================================================
# Macro: top-down vs bottom-up, build-your-own GDP, Monte Carlo quad forecast
# ==================================================================================
with tab_macro:
    if tab_macro.open:
        mac_asset, mac_px = compare_box("Compare with (pick one or type any ticker)", "macro_asset")
        if mac_asset is None:
            st.info("Pick or type a ticker to compare with.")
        else:
            macro_tab.render(winner_num, mac_px, mac_asset, load_macro_inputs, COLORS)

# ==================================================================================
# Warning signals: indicators said to move before stocks, tested (signals_tab.py)
# ==================================================================================
with sub_sig or NO_TAB:
    if sub_open(sub_sig):
        signals_tab.render(ctx)
