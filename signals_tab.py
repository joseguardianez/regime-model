"""
The Signals sub-tab: indicators said to move before stocks, each turned into a
warning and tested against what the market did next.
"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import cboe_tab
from app_calc import compute_signal, forward_returns, lag_verdict
from app_data import cached_lead_lag as lead_lag
from app_data import load_signal_prices
from app_settings import COLORS, REGIMES, SIGNALS
from app_ui import yahoo_url


def render(ctx):
    """Draw the tab. `ctx` holds the page's data and settings (see streamlit_app.py)."""
    prices, score, winner_num, last = ctx.prices, ctx.score, ctx.winner_num, ctx.last
    start, lookback, chosen, compare_box = ctx.start, ctx.lookback, ctx.chosen, ctx.compare_box
    st.markdown(
        "Indicators that are often said to move **before** stocks do. Each one is turned into "
        "a simple risk-off warning (1) or all-clear (0), tested for whether it leads or lags the "
        "market, and checked against what the market did next. None of them is reliable on its "
        "own; the point is to test them.")
    sig_asset, asset_px = compare_box("Test against (pick one or type any ticker)", "sig_asset")
    if sig_asset is None:
        st.info("Pick or type a ticker in Test against to test the signals.")
        st.stop()
    if not chosen:
        st.info("Pick at least one signal in the sidebar.")
        st.stop()

    sig_tickers = sorted({t for name in chosen for t in SIGNALS[name]["tickers"]})
    sig_px = load_signal_prices(tuple(sig_tickers), str(start)).reindex(prices.index).ffill()

    signals = {}
    for name in chosen:
        result = compute_signal(SIGNALS[name], sig_px, lookback)
        if result is None:
            st.warning(f"No data from Yahoo for {name}; skipping it.")
        else:
            signals[name] = result

    # The regime model itself, as a baseline to compare against
    regime_risk_on = (score["Disinflation"] + score["Reflation"]
                      - score["Stagflation"] - score["Deflation"])
    regime_warning = winner_num.isin([3, 4]).astype(float).where(winner_num.notna())

    # Combined warning score: how many signals are flashing risk-off each day
    flags = pd.DataFrame({name: s["warning"] for name, s in signals.items()})
    warn_score = flags.sum(axis=1, min_count=1)
    n_live = int(flags.loc[last].notna().sum()) if len(flags.columns) else 0
    today_score = int(warn_score.loc[last]) if pd.notna(warn_score.loc[last]) else 0

    c1, c2, c3 = st.columns(3)
    c1.metric("Signals warning today", f"{today_score} of {n_live}")
    c2.metric("Regime model today", REGIMES[int(winner_num[last]) - 1])
    if n_live:
        level = today_score / n_live
        mood = "Risk-off" if level >= 0.6 else "Mixed" if level >= 0.4 else "Risk-on"
        c3.metric("Overall read", mood)

    # Status table
    rows = []
    for name, s in list(signals.items()) + [("Regime model (baseline)", None)]:
        if s is None:
            risk_on, warning, value = regime_risk_on, regime_warning, None
        else:
            risk_on, warning, value = s["risk_on"], s["warning"], s["level"].loc[last]
        corr = lead_lag(risk_on, asset_px)
        best, verdict = lag_verdict(corr)
        avg_warn, avg_clear, share = forward_returns(warning, asset_px)
        flag_now = warning.loc[last]
        rows.append({
            "Signal": name,
            "Latest value": "" if value is None or pd.isna(value) else f"{value:.3f}",
            "Today": "" if pd.isna(flag_now) else ("WARNING" if flag_now == 1 else "All clear"),
            "Lead / lag vs " + sig_asset: verdict,
            "Corr. with next 20 days": round(corr[20], 2),
            f"{sig_asset} next 20d after warning": f"{avg_warn:+.1%}" if pd.notna(avg_warn) else "",
            f"{sig_asset} next 20d otherwise": f"{avg_clear:+.1%}" if pd.notna(avg_clear) else "",
            "% of days warning": f"{share:.0%}" if pd.notna(share) else "",
        })
    st.subheader("Signal scorecard")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(
        "Lead / lag: the shift where the signal best matches the asset's 20-day return. "
        "'Leads' means it matched returns that hadn't happened yet. A useful warning signal has "
        "a lower 'next 20d after warning' than 'otherwise'.")

    # Warning score over time
    st.subheader("Combined warning score")
    fig3 = make_subplots(specs=[[{"secondary_y": True}]])
    fig3.add_trace(go.Scatter(x=warn_score.index, y=warn_score, name="Signals warning",
                              line=dict(color="#d62728", width=1), fill="tozeroy",
                              fillcolor="rgba(214,39,40,0.15)"), secondary_y=False)
    fig3.add_trace(go.Scatter(x=asset_px.index, y=asset_px, name=sig_asset,
                              line=dict(color="black", width=2)), secondary_y=True)
    fig3.update_yaxes(title_text="Signals warning", range=[0, max(len(signals), 1)],
                      secondary_y=False)
    fig3.update_yaxes(title_text=f"{sig_asset} price", secondary_y=True)
    fig3.update_layout(height=420, hovermode="x unified", legend=dict(orientation="h", y=1.1),
                       xaxis=dict(rangeslider=dict(visible=True)), margin=dict(t=40))
    st.plotly_chart(fig3, width="stretch")

    # What happened next, by warning score
    fwd = asset_px.shift(-20) / asset_px - 1
    by_score = (pd.DataFrame({"score": warn_score, "fwd": fwd}).dropna()
                .groupby("score")["fwd"].agg(days="size", avg="mean",
                                             up=lambda s: (s > 0).mean()))
    by_score.index = by_score.index.astype(int)
    by_score = by_score.rename_axis("Signals warning").reset_index()
    by_score["avg"] = by_score["avg"].map(lambda x: f"{x:+.1%}")
    by_score["up"] = by_score["up"].map(lambda x: f"{x:.0%}")
    by_score.columns = ["Signals warning", "Days", f"Avg {sig_asset} next 20 days",
                        f"% of times {sig_asset} rose"]
    st.write(f"**What {sig_asset} did over the next 20 trading days, by warning score**")
    st.dataframe(by_score, hide_index=True, width="stretch")

    # One signal in detail
    st.subheader("Look at one signal")
    pick = st.selectbox("Signal", list(signals), key="sig_pick")
    s = signals[pick]
    st.caption(SIGNALS[pick]["about"] + "  \nOn Yahoo Finance: " + " · ".join(
        f"[{t.replace('^', chr(92) + '^')}]({yahoo_url(t)})"      # \^ so ^VIX isn't read as a footnote
        for t in SIGNALS[pick]["tickers"]))
    fig4 = make_subplots(specs=[[{"secondary_y": True}]])
    fig4.add_trace(go.Scatter(x=s.index, y=s["level"], name=pick,
                              line=dict(color="#2a7de1", width=1.5)), secondary_y=False)
    warn_days = s["level"].where(s["warning"] == 1)
    fig4.add_trace(go.Scatter(x=s.index, y=warn_days, name="Warning", mode="markers",
                              marker=dict(color="#d62728", size=3)), secondary_y=False)
    fig4.add_trace(go.Scatter(x=asset_px.index, y=asset_px, name=sig_asset,
                              line=dict(color="black", width=1.5)), secondary_y=True)
    kind = SIGNALS[pick]["kind"]
    if kind in ("vixterm", "curve"):
        fig4.add_hline(y=1 if kind == "vixterm" else 0, line_dash="dash", line_color="gray",
                       secondary_y=False)
    fig4.update_layout(height=420, hovermode="x unified", legend=dict(orientation="h", y=1.1),
                       xaxis=dict(rangeslider=dict(visible=True)), margin=dict(t=40))
    st.plotly_chart(fig4, width="stretch")

    corr = lead_lag(s["risk_on"], asset_px)
    best, verdict = lag_verdict(corr)
    bar = go.Figure(go.Bar(x=corr.index, y=corr.values,
                           marker_color=["#2a7de1" if i == best else "#bbbbbb" for i in corr.index]))
    bar.add_vline(x=0, line_dash="dash", line_color="gray")
    bar.update_layout(height=280, margin=dict(t=30),
                      title=f"{verdict}: correlation with {sig_asset}'s 20-day return",
                      xaxis_title="Window ends N trading days from today "
                                  "(negative = past, positive = future)",
                      yaxis_title="Correlation")
    st.plotly_chart(bar, width="stretch")

    export = pd.DataFrame({f"{name} {col}": s[col]
                           for name, s in signals.items() for col in s.columns})
    export["Signals warning"] = warn_score
    export[sig_asset] = asset_px
    st.download_button("Download signals CSV", export.to_csv(index_label="Date"),
                       "warning_signals.csv", "text/csv")

    cboe_tab.render(winner_num, asset_px, sig_asset, lead_lag, lag_verdict, COLORS, REGIMES)
