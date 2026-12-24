"""
Start here: one screen with today's regime, what the model does, what the testing found
(including what didn't work) and the live paper-trading record since the rules were locked.
"""
import json
import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
LIVE_COLORS = {"Four buckets, equal weight": "#2a7de1", "Four buckets + gamma cut": "#9467bd",
               "Four buckets + vol target": "#2ca02c", "Lab's optimized pick": "#ff7f0e",
               "Buy & hold QQQ": "#222222", "Buy & hold SPY": "#888888"}


def ml_numbers():
    """2015+ results of the ML lab's pick and plain equal weight, from ml_all.json."""
    path = os.path.join(HERE, "ml_all.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        rows = {r["Strategy"]: r for r in json.load(f).get("summary", [])}
    pick, ew = rows.get("ML model (Walk-forward picks)"), rows.get("4 buckets equally (Walk-forward picks)")
    if not pick or not ew:
        return None
    return {"pick_dd": pick["2015+ worst drop"], "ew_dd": ew["2015+ worst drop"],
            "pick_sharpe": pick["2015+ Sharpe"], "ew_sharpe": ew["2015+ Sharpe"]}


def regime_since(winner_num):
    w = winner_num.dropna()
    if w.empty:
        return None
    changed = w[w != w.iloc[-1]]
    later = w.index[w.index > changed.index[-1]] if len(changed) else w.index
    return later[0]


def render(winner_num, score, regimes, colors, smooth_days, lag_days, lag_text):
    last = winner_num.last_valid_index()
    today = regimes[int(winner_num.loc[last]) - 1]
    since = regime_since(winner_num)
    c1, c2, c3 = st.columns(3)
    c1.metric("Today's regime", today, help="The group of stocks with the most buy votes, "
              f"averaged over the last {smooth_days} trading days.")
    c2.metric(f"In {today} since", f"{since:%b %d, %Y}" if since is not None else "")
    c3.metric(f"Buy votes in {today}", f"{score.loc[last, today]:.0%}",
              help="Share of that group's stocks voting buy, averaged over the smoothing window.")
    st.caption("Buy votes by group: " + " · ".join(
        f"{r} {score.loc[last, r]:.0%}" for r in regimes) + f" · as of {last:%b %d, %Y}")

    st.markdown(
        "**What it does.** Twenty stocks are split into four groups by the economic regime "
        "each has done best in: Disinflation, Reflation, Stagflation and Deflation. Every day "
        "each stock votes buy or sell from its MACD and RSI, and the group with the most buy "
        f"votes over the last {smooth_days} trading days is the market's current regime.")

    ml = ml_numbers()
    lag_line = (f"The regime lines up best with QQQ's return from about {lag_days} trading days "
                "earlier, so it tells you what regime the market is in, not what comes next."
                if lag_days and lag_days > 2 else
                f"Its timing against QQQ: {lag_text.lower()}. It tells you what regime the market "
                "is in, not what comes next.")
    vol_line = ("Holding all four groups and investing less when big swings are forecast cut "
                f"the worst drop from {abs(ml['ew_dd']):.0%} to {abs(ml['pick_dd']):.0%} since 2015, "
                f"with about the same return per unit of risk (Sharpe {ml['ew_sharpe']:.2f} → "
                f"{ml['pick_sharpe']:.2f}).") if ml else \
        "Holding all four groups and investing less when big swings are forecast was the " \
        "one machine-learning idea that held up."
    st.markdown(
        "**What the testing found**\n"
        f"1. **It identifies; it doesn't forecast.** {lag_line}\n"
        f"2. **Sizing by volatility held up.** {vol_line}\n"
        "3. **What didn't work.** Machine learning that rotates between the groups lost to "
        "simply holding all four equally, and most warning signals move with or after the "
        "market, not before it.")

    st.subheader("Live track record")
    path = os.path.join(HERE, "tracker.csv")
    if not os.path.exists(path):
        st.info("The paper-trading record starts after the first daily update.")
    else:
        nav = pd.read_csv(path, index_col="Date", parse_dates=True)
        days = len(nav) - 1
        st.caption(f"Paper trades with rules locked on {nav.index[0]:%b %d, %Y}, updated every "
                   f"trading evening. Nothing here was fitted to these days, so it's the honest "
                   f"test. {days} trading days so far" +
                   (", far too few to judge yet." if days < 60 else "."))
        growth = nav / nav.iloc[0] - 1
        fig = go.Figure([go.Scatter(x=growth.index, y=growth[c], name=c, mode="lines",
                                    line=dict(color=LIVE_COLORS.get(c), width=2.2 if
                                              c.startswith("Four buckets + vol") else 1.4,
                                              dash="dot" if c.startswith("Buy & hold") else None))
                         for c in growth])
        fig.update_layout(height=320, yaxis_tickformat="+.0%", hovermode="x unified",
                          legend=dict(orientation="h", y=-0.2), margin=dict(t=10, l=10, r=10))
        st.plotly_chart(fig, width="stretch")
        res = pd.DataFrame({"Portfolio": nav.columns,
                            "Since start": [f"{nav[c].iloc[-1] / nav[c].iloc[0] - 1:+.1%}"
                                            for c in nav.columns]})
        st.dataframe(res, hide_index=True, width="stretch")
        st.caption("Rules for each portfolio are in the Tracker tab.")

    st.subheader("Where to look next")
    st.markdown(
        "- **Regime model**: the daily votes, the regime chart and the lag test.\n"
        "- **Warning signals**: indicators said to move before stocks, scored on what "
        "followed, plus options levels.\n"
        "- **Macro**: the class's top-down quad from GDP and inflation next to this "
        "bottom-up one.\n"
        "- **Backtest**: trading rules built on the regimes, and the Lab with the optimizer "
        "and machine learning.\n"
        "- **Tracker**: the paper trades in detail.")
