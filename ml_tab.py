"""
Lab section 6: ML everything. Shows what ml_lab.py (run every night by the daily job) found:
today's pick, out-of-sample results, every setup it tried, what each input is worth, and
the crash gauge.
"""
import json
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "ml_all.json")
LIVE = os.path.join(HERE, "ml_live.csv")
REGIMES = ["Disinflation", "Reflation", "Stagflation", "Deflation"]


@st.cache_data(ttl=60 * 60)
def load(mtime):
    with open(RESULTS) as f:
        return json.load(f)


def results():
    if not os.path.exists(RESULTS):
        return None
    return load(os.path.getmtime(RESULTS))


def pct(x, plus=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    return f"{x:+.1%}" if plus else f"{x:.0%}"


def headline():
    """One line for the top of the Regime model tab."""
    res = results()
    if not res or "Walk-forward picks" not in res.get("today", {}):
        return None
    t, w = res["today"]["Walk-forward picks"], res["warning"]
    return (f"**ML model today:** all 4 buckets, **{t['invested']:.0%} invested** (volatility "
            f"forecast {t['vol_forecast']:.0%} a year) · crash gauge **{w['today']:.0%}** chance "
            f"of a 5%+ QQQ drop within a month (normal: {w['base_rate']:.0%}). Details in Lab → 6.")


def render(yahoo_url):
    st.subheader("6. ML everything (retrained every night)")
    res = results()
    if res is None:
        st.info("The daily job builds this after the market closes; it shows up here after its "
                "first run.")
        return
    st.markdown(
        "Every signal on the site goes into one table: each bucket's momentum, volatility and "
        "BUY/SELL votes, your 20-stock regime vote, the VIX family, dealer gamma, both macro "
        "quads, all 13 Cboe indexes, the credit and growth ratios, the yield curve and the "
        "expiration calendar. Three jobs are learned from it, **walk-forward** (each year is "
        "predicted by models trained only on earlier years, with a one-month gap):\n"
        "- **Which buckets** to hold: boosted trees and a linear model each rank the 4 buckets "
        "on their expected next-month return vs the others.\n"
        "- **How much to invest**: boosted trees forecast whether the buckets will beat "
        "T-bills next month, and a linear model forecasts next month's volatility; investing "
        "15% ÷ forecast volatility (never more than 100%) is a volatility target.\n"
        "- **Crash gauge**: the chance QQQ is down 5% or more at some point in the next month.\n\n"
        "Each January the tree models tune themselves on the two years before: they try three "
        "model sizes, then leave out any group of inputs that made those two years worse.")
    st.caption(f"Data through {res['data_through']} · retrained {res['built']} · "
               f"took {res['seconds']}s · model version {res['version']}")

    # ---- Today ------------------------------------------------------------------------------
    for src, t in res["today"].items():
        names = "; ".join(f"**{r}** {t['weights'][r]:.0%}: " +
                          ", ".join(f"[{x}]({yahoo_url(x)})" for x in t["names"].get(r, []))
                          for r in REGIMES if t["weights"][r] > 0)
        trees = sorted((v, r) for r, v in t["tree_scores"].items() if v is not None)
        tree_txt = ", ".join(r for _, r in reversed(trees[-2:]))
        st.info(f"**Today ({src})**: {names}. **{t['invested']:.0%} invested** (volatility "
                f"forecast {t['vol_forecast']:.0%} a year; the rest earns T-bill interest). "
                f"If it rotated, the trees would hold {tree_txt}.")
    w = res["warning"]
    st.metric("Crash gauge", f"{w['today']:.0%}",
              f"{w['today'] - w['base_rate']:+.0%} vs normal ({w['base_rate']:.0%})",
              delta_color="inverse",
              help="Chance QQQ trades 5% or more below today's close at some point in the next "
                   f"21 trading days ({w['gauge']}).")

    # ---- Results ----------------------------------------------------------------------------
    st.write(f"**Results.** All out of sample; from {res['select_from'][:4]} so every setup has "
             "two earlier years of its own results to compare.")
    summ = pd.DataFrame(res["summary"])
    for c in summ.columns:
        if "per year" in c or "worst drop" in c:
            summ[c] = summ[c].map(lambda x: pct(x, True))
        elif "Sharpe" in c:
            summ[c] = summ[c].map(lambda x: "" if x is None else f"{x:.2f}")
    st.dataframe(summ, hide_index=True, width="stretch")
    cv = res["curves"]
    dates = pd.to_datetime(cv["dates"])
    fig = go.Figure([go.Scatter(x=dates, y=np.array(v) * 10000, name=k,
                                line=dict(width=2.6 if k.startswith("ML model") else 1.2))
                     for k, v in cv["series"].items()])
    fig.update_layout(height=420, yaxis_type="log", hovermode="x unified", margin=dict(t=40),
                      title=f"Growth of $10,000 from {res['select_from'][:4]} (log scale)",
                      legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch")
    st.markdown(
        "**What each line is.** *ML model*: all 4 buckets, sized by the volatility forecast. "
        "*Self-picking*: each month, whichever of the 16 setups below did best over the past "
        "2 years. *4 buckets equally*: 25% each, always invested. *Lab's optimized pick*: the "
        "Tracker's rules, chosen from 2010-2018 data, so its early years are in sample.")

    with st.expander("Every setup it tried (which buckets × how much to invest)"):
        for src, rows in res["candidates"].items():
            st.write(f"**{src}**")
            df = pd.DataFrame(rows).sort_values("Sharpe", ascending=False)
            df["Per year"] = df["Per year"].map(lambda x: pct(x, True))
            df["Worst drop"] = df["Worst drop"].map(lambda x: pct(x, True))
            df["Sharpe"] = df["Sharpe"].map(lambda x: "" if x is None else f"{x:.2f}")
            st.dataframe(df, hide_index=True, width="stretch")
        st.caption("Months picked = how often the self-picking version chose that setup.")

    # ---- What each input is worth --------------------------------------------------------
    st.write("**What each group of inputs is worth.** For every year it never trained on, "
             "the group's values are shuffled across days and the predictions are scored "
             "again. The drop is what the group added: above 0 helped, 0 or below did nothing "
             "or hurt.")
    imp = res["importance"]
    show = [k for k in imp if k.endswith("Walk-forward picks") or k == "Crash warning"]
    groups = sorted({g for k in show for g in imp[k]})
    fig_i = go.Figure([go.Bar(y=groups, x=[imp[k].get(g) for g in groups], name=k,
                              orientation="h") for k in show])
    fig_i.update_layout(height=520, barmode="group", margin=dict(t=20, l=10),
                        legend=dict(orientation="h", y=-0.1),
                        xaxis_title="Drop in prediction score when the group is scrambled")
    st.plotly_chart(fig_i, width="stretch")
    tbl = pd.DataFrame({k: imp[k] for k in imp}).reindex(groups)
    helped = (tbl > 0.005).sum(axis=1)
    useless = [g for g in groups if helped.get(g, 0) == 0]
    if useless:
        st.write("**Helped none of the 5 models:** " + ", ".join(useless) + ".")
    info = pd.DataFrame({"Input group": list(res["groups"]),
                         "What it is": list(res["groups"].values())})
    with st.expander("What each input group is, and every score"):
        st.dataframe(info, hide_index=True, width="stretch")
        st.dataframe(tbl.round(3).reset_index(names="Input group"), hide_index=True,
                     width="stretch")

    # ---- Crash gauge -------------------------------------------------------------------------
    st.write(f"**Crash gauge vs single signals** (area under the curve since "
             f"{res['select_from'][:4]}: 0.5 = no better than a coin flip, 1 = perfect).")
    auc = pd.DataFrame([{"Gauge or signal": k, "Score": v} for k, v in w["auc"].items()])
    auc = auc.sort_values("Score", ascending=False)
    auc["Score"] = auc["Score"].map(lambda x: "" if x is None else f"{x:.3f}")
    st.dataframe(auc, hide_index=True, width="stretch")
    h = w["history"]
    fig_w = go.Figure(go.Scatter(x=pd.to_datetime(h["dates"]), y=h["prob"], name="Crash gauge",
                                 line=dict(color="#d62728")))
    fig_w.add_hline(y=w["base_rate"], line_dash="dash", line_color="gray",
                    annotation_text="normal")
    fig_w.update_layout(height=260, margin=dict(t=20), yaxis_tickformat=".0%")
    st.plotly_chart(fig_w, width="stretch")

    with st.expander("Year by year: settings it chose, groups it left out, scores"):
        for k, rows in res["years"].items():
            st.write(f"**{k}**")
            df = pd.DataFrame(rows)
            st.dataframe(df, hide_index=True, width="stretch")
        st.caption("Score = average rank correlation between predictions and what happened "
                   "(rotation and timing) or area under the curve (crash gauge). 'past 2 years' "
                   "is what it tuned on, 'this year' is the unseen year.")
    if os.path.exists(LIVE):
        with st.expander("Live log: what the model said each night"):
            st.dataframe(pd.read_csv(LIVE).iloc[::-1], hide_index=True, width="stretch")
            st.caption("Recorded the night it was said, so this is the only part that was never "
                       "looked at before being written down.")
