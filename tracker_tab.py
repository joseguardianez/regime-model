"""
The Tracker tab: paper trading from Nov 30, 2026, and the daily alerts.
"""
import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import lab
from app_data import read_repo_file
from app_ui import pct_cols


def render(ctx):
    """Draw the tab. `ctx` holds the page's data and settings (see streamlit_app.py)."""

    st.markdown(
        f"**Paper trading, starting with $10,000 at the close on "
        f"{pd.Timestamp(lab.TRACK_START):%B %d, %Y}.** The rules were locked that day and "
        "never change, so this is the one test nothing can be fitted to. A GitHub job "
        "updates it every weekday evening after the market closes.")
    st.dataframe(pd.DataFrame({"Portfolio": list(lab.TRACKED),
                               "Rules": list(lab.TRACKED.values())}),
                 hide_index=True, width="stretch")
    trk_path, trk_status_path = read_repo_file("tracker.csv"), read_repo_file("status.json")
    if trk_path is None:
        st.info("The first daily update hasn't run yet. Check back after the market closes.")
    else:
        trk_nav = pd.read_csv(trk_path, index_col="Date", parse_dates=True)
        trk_days = len(trk_nav) - 1
        if trk_days < 1:
            st.info(f"Started on {trk_nav.index[0]:%b %d, %Y}. Results show up after the "
                    "next trading day.")
        trk_last = trk_nav.iloc[-1]
        trk_cols = st.columns(3)
        for k, c in enumerate(trk_nav.columns):
            trk_cols[k % 3].metric(c, f"${trk_last[c]:,.0f}", f"{trk_last[c] / 10000 - 1:+.2%}")
        if trk_days >= 1:
            fig_trk = go.Figure([go.Scatter(
                x=trk_nav.index, y=trk_nav[c], name=c,
                line=dict(width=1.2 if c.startswith("Buy") else 2.2,
                          dash="dot" if c.startswith("Buy") else None)) for c in trk_nav])
            fig_trk.update_layout(height=380, hovermode="x unified", margin=dict(t=30),
                                  title=f"Growth of $10,000 ({trk_days} trading days)",
                                  legend=dict(orientation="h", y=-0.15))
            st.plotly_chart(fig_trk, width="stretch")
            trk_ret = trk_nav.pct_change().dropna()
            trk_table = pd.DataFrame({
                "Total return": trk_nav.iloc[-1] / 10000 - 1,
                "Worst drop": (trk_nav / trk_nav.cummax() - 1).min(),
                "Best day": trk_ret.max(), "Worst day": trk_ret.min()})
            st.dataframe(pct_cols(trk_table.reset_index(names="Portfolio"),
                                  ["Total return", "Worst drop", "Best day", "Worst day"]),
                         hide_index=True, width="stretch")
            if trk_days < 60:
                st.caption("A few weeks of results say almost nothing; give it months.")
    trk_status = None
    if trk_status_path is not None:
        with open(trk_status_path) as f:
            trk_status = json.load(f)
    if trk_status and "regime" in trk_status:
        st.subheader(f"Latest readings ({pd.Timestamp(trk_status['date']):%b %d, %Y})")
        tk1, tk2, tk3, tk4 = st.columns(4)
        tk1.metric("Regime model", trk_status["regime"])
        tk2.metric("Dealer gamma", "n/a" if trk_status["gex_bn"] is None
                   else f"${trk_status['gex_bn']:.2f}bn", trk_status["gamma"] or "",
                   delta_color="off")
        tk3.metric("VIX / VIX3M (5d)", f"{trk_status['vix_vs_vix3m_5d']:.2f}",
                   "fear" if trk_status["fear"] else "calm", delta_color="off")
        tk4.metric("GDP/CPI quad", trk_status["macro_quad"])
        if trk_status.get("cor1m_z") is not None:
            st.write(f"**COR1M early warning:** {'ON' if trk_status['early_warning'] else 'off'} "
                     f"(COR1M {trk_status['cor1m']:.2f}, Z-score 10'd "
                     f"{trk_status['cor1m_z']:+.1f}, correlation composite "
                     f"{trk_status['cor_composite']:+.1f}).")
        st.write("**What each portfolio holds now**")
        st.dataframe(pd.DataFrame([
            {"Portfolio": name, "Invested": f"{hold['invested']:.0%}",
             "Buckets": "; ".join(f"{r}: {', '.join(t)}" for r, t in hold["buckets"].items())}
            for name, hold in trk_status["holdings"].items()]), hide_index=True, width="stretch")
        st.write("**Coming up:** " + ", ".join(
            f"{ev['event']} {pd.Timestamp(ev['date']):%a %b %d}"
            for ev in trk_status["upcoming_expirations"][:4]))
    st.markdown(
        "**Alerts.** When the regime flips, dealer gamma changes sign, VIX crosses VIX3M, the "
        "GDP/CPI quad or the Lab's pick changes, the COR1M early warning turns on or off, or "
        "an expiration is 1-2 days away, the daily job opens an issue in the GitHub repo, and "
        "GitHub emails you. "
        "[See all alerts](https://github.com/joseguardianez/regime-model/issues?q=label%3Aalert)")
