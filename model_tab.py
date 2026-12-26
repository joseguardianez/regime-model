"""
The Regime model tab: today's votes, the regime chart, the lag test and the
daily table.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import cboe
import cboe_tab
import data_sources as ds
import ml_tab
from app_calc import lag_test
from app_settings import COLORS, REGIMES
from app_ui import yahoo_column, yahoo_url


def render(ctx):
    """Draw the tab. `ctx` holds the page's data and settings (see streamlit_app.py)."""
    buckets, outside, votes, raw = ctx.buckets, ctx.outside, ctx.votes, ctx.raw
    score, winner_num, last, compare_box = ctx.score, ctx.winner_num, ctx.last, ctx.compare_box
    cboe_closes, _ = cboe_tab.load_cboe_data()
    warn_now = cboe_tab.warning_now(cboe_closes, int(winner_num[last]))
    if warn_now:
        st.warning(f"**Early warning:** Cboe's 1-month implied correlation (COR1M) is rising "
                   f"(Z-score 10'd {warn_now:+.1f}) while the stock vote says "
                   f"{REGIMES[int(winner_num[last]) - 1]}. See Warning signals.")
    ml_line = ml_tab.headline()
    if ml_line:
        st.caption(ml_line)
    # Headline: current regime and how each score moved over the last week
    cols = st.columns(5)
    cols[0].metric("Current regime", REGIMES[int(winner_num[last]) - 1])
    week_ago = score.index[max(score.index.get_loc(last) - 5, 0)]
    for col, r in zip(cols[1:], REGIMES):
        col.metric(r, f"{score.loc[last, r]:.2f}",
                   f"{score.loc[last, r] - score.loc[week_ago, r]:+.2f} vs 1 wk ago")

    # Chart 1: regime scores with an outside asset on the right axis
    asset, asset_px = compare_box("Compare against (pick one or type any ticker)", "cmp_model")
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    for r in REGIMES:
        fig.add_trace(go.Scatter(x=score.index, y=score[r], name=r,
                                 line=dict(color=COLORS[r], width=1.5)), secondary_y=False)
    if asset:
        fig.add_trace(go.Scatter(x=asset_px.index, y=asset_px, name=asset,
                                 line=dict(color="black", width=2)), secondary_y=True)
    fig.update_yaxes(title_text="Regime score (share of stocks voting buy)", range=[0, 1],
                     secondary_y=False)
    fig.update_yaxes(title_text=f"{asset} price" if asset else "", secondary_y=True)
    fig.update_layout(height=520, hovermode="x unified", legend=dict(orientation="h", y=1.08),
                      xaxis=dict(rangeslider=dict(visible=True)), margin=dict(t=40))
    st.plotly_chart(fig, width="stretch")

    # Chart 2: Regime Winner, with Cboe options flows on top if picked
    cb_avail = [t for t in ds.CBOE_SERIES if t in cboe_closes
                and cboe_closes[t].notna().sum() > 60]
    cb_pick = st.multiselect(
        "Overlay Cboe options flows (Z-Score 10'd, right axis)", cb_avail, key="regime_cboe",
        format_func=lambda t: f"{t}: {ds.CBOE_SERIES[t][0]}",
        help="The class Tactical flow for each Cboe index: 5-day average of its 21-day "
             "z-score × 3. More in Warning signals.")
    fig2 = make_subplots(specs=[[{"secondary_y": True}]])
    fig2.add_trace(go.Scatter(x=winner_num.index, y=winner_num, line_shape="hv",
                              line=dict(color="black", width=1), name="Regime Winner"),
                   secondary_y=False)
    for t in cb_pick:
        fl = cboe.z_10d(cboe_closes[t])
        fl = fl.reindex(fl.index.union(winner_num.index)).ffill(limit=3).reindex(winner_num.index)
        d = cboe.direction(cboe_closes[t], asset_px.reindex(cboe_closes.index)) if asset else np.nan
        fig2.add_trace(go.Scatter(x=fl.index, y=fl, line=dict(width=1.2), opacity=0.8,
                                  name=f"{t} ({cboe.direction_label(d)})"), secondary_y=True)
    fig2.update_layout(height=300 if cb_pick else 220, title="Regime Winner",
                       margin=dict(t=40), legend=dict(orientation="h", y=-0.2),
                       yaxis=dict(tickvals=[1, 2, 3, 4],
                                  ticktext=[f"{i + 1} {r}" for i, r in enumerate(REGIMES)]))
    fig2.update_yaxes(range=[-11, 11], title_text="Z-Score 10'd" if cb_pick else "",
                      showgrid=False, visible=bool(cb_pick), secondary_y=True)
    st.plotly_chart(fig2, width="stretch")

    left, right = st.columns(2)

    # Lag test
    with left:
        st.subheader("Lag test")
        if asset:
            regime_for_lag = st.selectbox("Regime score", REGIMES, index=0)
            corr = lag_test(score[regime_for_lag], asset_px)
            best = int(corr.idxmax())
            st.write(f"**{regime_for_lag}** matches **{asset}**'s 20-day return best "
                     f"**{best} trading days back** (correlation {corr[best]:.2f}, "
                     f"vs {corr[0]:.2f} today).")
            bar = go.Figure(go.Bar(x=corr.index, y=corr.values,
                                   marker_color=["#2a7de1" if i == best else "#bbbbbb"
                                                 for i in corr.index]))
            bar.update_layout(height=280, xaxis_title="Days back", yaxis_title="Correlation",
                              margin=dict(t=10))
            st.plotly_chart(bar, width="stretch")
        else:
            st.info("Pick or type a ticker in Compare against to run the lag test.")

    # Latest votes
    with right:
        st.subheader(f"Votes on {last.date()}")
        latest = pd.DataFrame(
            [(r, t, "BUY" if votes.loc[last, t] == 1 else "SELL")
             for r in REGIMES for t in buckets[r]],
            columns=["Regime", "Stock", "Vote"])
        latest["Stock"] = latest["Stock"].map(yahoo_url)
        st.dataframe(latest, hide_index=True, width="stretch", height=280,
                     column_config={"Stock": yahoo_column("Stock")})
        st.caption("Click a stock to open its Yahoo Finance page.")

    # Full data download
    table = votes.copy()
    for r in REGIMES:
        table[f"{r} (Raw Votes%)"] = raw[r]
        table[f"{r} score"] = score[r]
    table["Regime Winner"] = winner_num
    # "price" in the name keeps a compared stock (e.g. NVDA) from clashing with its vote column
    table = table.join(outside.add_suffix(" price"))
    with st.expander("All data"):
        st.dataframe(table.dropna(subset=["Regime Winner"]).iloc[::-1], width="stretch")
    st.download_button("Download CSV", table.to_csv(index_label="Date"), "regime_output.csv",
                       "text/csv")
