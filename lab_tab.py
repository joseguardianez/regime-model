"""
The Lab sub-tab: options expirations, dealer gamma, a GDP/CPI quad, the optimizer
and the machine-learning results (research code in lab.py and ml_lab.py).
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import lab
import ml_tab
from app_calc import quad_for_dates
from app_data import load_asset, load_gex, load_macro_inputs, run_lab, run_ml_lab
from app_settings import REGIMES
from app_ui import num_cols, pct_cols, yahoo_url


def render(ctx):
    """Draw the tab. `ctx` holds the page's data and settings (see streamlit_app.py)."""
    buckets, winner_num = ctx.buckets, ctx.winner_num
    st.markdown(
        "Extra research to make the model better: options **expiration dates**, dealer "
        "**gamma**, a **GDP/CPI quad** from real economic data, and an **optimizer** that "
        "tries 120+ versions of the model (relative strength, sector ETFs, buckets re-picked "
        "every year) and the extra filters. It picks the best version using **2010-2018 only**, "
        "then grades it on **2019 onward**, years it never saw.")
    qqq_long = load_asset("QQQ", "2005-01-01")
    now = pd.Timestamp.today().normalize()
    exp_cal = lab.expiration_calendar(2005, now.year + 1)

    # ---- 1. Expirations ----------------------------------------------------------------
    st.subheader("1. Options expirations")
    upcoming = exp_cal[exp_cal["Date"] >= now].head(8).copy()
    upcoming["Days away"] = (upcoming["Date"] - now).dt.days
    upcoming["Date"] = upcoming["Date"].dt.strftime("%a %b %d, %Y")
    e1, e2 = st.columns([2, 3])
    with e1:
        st.write("**Coming up**")
        st.dataframe(upcoming, hide_index=True, width="stretch")
        st.caption("Monthly stock and index options expire on the third Friday (the day before "
                   "if it's a holiday). Quad witching is the March, June, September and December "
                   "one. VIX options and futures expire on a Wednesday, 30 days before the next "
                   "month's third Friday. Holidays here follow the usual NYSE schedule.")
    if len(qqq_long.dropna()) > 300:
        effects, by_off = lab.expiration_effects(qqq_long.pct_change(), exp_cal)
        with e2:
            st.write(f"**What QQQ did around expirations** "
                     f"({qqq_long.index[0]:%Y}-{qqq_long.index[-1]:%Y})")
            show = pct_cols(effects, ["Avg daily return"])
            show = pct_cols(show, ["% of days up", "Volatility (yearly)"], plus=False)
            show["Avg daily return"] = effects["Avg daily return"].map(lambda x: f"{x:+.3%}")
            st.dataframe(show, hide_index=True, width="stretch")
        fig_ox = go.Figure(go.Bar(x=by_off.index.astype(int), y=by_off.values,
                                  marker_color=["#d62728" if v < 0 else "#2a7de1"
                                                for v in by_off.values]))
        fig_ox.update_layout(height=260, margin=dict(t=40), yaxis_tickformat=".2%",
                             title="QQQ average daily return by trading day around monthly "
                                   "expiration (0 = expiration day)",
                             xaxis_title="Trading days from expiration")
        st.plotly_chart(fig_ox, width="stretch")

    # ---- 2. Gamma ------------------------------------------------------------------------
    st.subheader("2. Dealer gamma (GEX) and dark-pool buying (DIX)")
    try:
        gx = load_gex()
        latest = gx.iloc[-1]
        g1, g2, g3 = st.columns(3)
        g1.metric(f"GEX on {gx.index[-1]:%b %d}", f"${latest['gex'] / 1e9:.2f} bn",
                  f"{(latest['gex'] - gx['gex'].iloc[-6]) / 1e9:+.2f} bn vs 1 wk ago")
        g2.metric("Gamma is", "Positive (calmer)" if latest["gex"] >= 0 else
                  "Negative (bigger swings)")
        g3.metric("DIX", f"{latest['dix']:.1%}",
                  f"{(latest['dix'] - gx['dix'].iloc[-6]) * 100:+.1f} pts vs 1 wk ago")
        st.caption("GEX estimates how much options dealers must buy or sell when the S&P 500 "
                   "moves 1%. Positive: dealers trade against the move, which tends to calm the "
                   "market. Negative: they trade with it, which tends to make swings bigger. DIX "
                   "is the share of dark-pool volume that is buying. Data: SqueezeMetrics, "
                   "since May 2011.")
        fig_gx = make_subplots(specs=[[{"secondary_y": True}]])
        fig_gx.add_trace(go.Bar(x=gx.index, y=gx["gex"] / 1e9, name="GEX ($bn)",
                                marker_color=np.where(gx["gex"] < 0, "#d62728", "#2a7de1")),
                         secondary_y=False)
        fig_gx.add_trace(go.Scatter(x=gx.index, y=gx["price"], name="S&P 500",
                                    line=dict(color="black", width=1.5)), secondary_y=True)
        fig_gx.update_layout(height=360, hovermode="x unified", margin=dict(t=30),
                             legend=dict(orientation="h", y=1.1),
                             xaxis=dict(rangeslider=dict(visible=True)))
        fig_gx.update_yaxes(title_text="GEX ($bn)", secondary_y=False)
        fig_gx.update_yaxes(title_text="S&P 500", secondary_y=True)
        st.plotly_chart(fig_gx, width="stretch")
        gt = lab.gex_table(gx["gex"], qqq_long)
        if len(gt):
            cols_ret = [c for c in gt.columns if "return" in c]
            cols_pct = [c for c in gt.columns if c.startswith("%") or "Volatility" in c]
            st.write("**What QQQ did over the next 20 trading days, by gamma level**")
            st.dataframe(pct_cols(pct_cols(gt, cols_ret), cols_pct, plus=False),
                         hide_index=True, width="stretch")
    except Exception as err:
        st.info(f"Couldn't load gamma data from SqueezeMetrics right now "
                f"({type(err).__name__}).")

    # ---- 3. Macro quad --------------------------------------------------------------------
    st.subheader("3. The quad from real economic data (GDP and CPI)")
    try:
        gdp, cpi, macro_note = load_macro_inputs()
        if macro_note:
            st.caption(macro_note)
        lab_index = qqq_long.dropna().index
        mq, mdetail = lab.macro_quads(gdp, cpi, lab_index)
        last_q = mdetail.dropna(subset=["Macro quad"]).iloc[-1]
        m1, m2, m3 = st.columns(3)
        m1.metric("GDP/CPI quad today", f"{int(last_q['Macro quad'])} "
                  f"{REGIMES[int(last_q['Macro quad']) - 1]}")
        m2.metric("Real GDP growth (YoY)", f"{last_q['GDP growth (YoY)']:.1%}",
                  "speeding up" if last_q["Growth speeding up"] == 1 else "slowing",
                  delta_color="normal" if last_q["Growth speeding up"] == 1 else "inverse")
        m3.metric("CPI inflation (YoY)", f"{last_q['CPI inflation (YoY)']:.1%}",
                  "speeding up" if last_q["Inflation speeding up"] == 1 else "slowing",
                  delta_color="inverse" if last_q["Inflation speeding up"] == 1 else "normal")
        cal_q = quad_for_dates(lab_index)
        both_c = pd.DataFrame({"m": mq, "c": cal_q}).dropna()
        both_m = pd.DataFrame({"m": mq, "w": winner_num}).dropna()
        st.caption(
            f"Growth or inflation 'speeding up' means its year-over-year rate is higher than "
            f"the last reading. Each number counts only from the day it was published (GDP about "
            f"a month after the quarter, CPI about two weeks after the month), using today's "
            f"revised figures. This quad matched the ETF_Bucketing calendar on "
            f"{(both_c['m'] == both_c['c']).mean():.0%} of days and your stock model's Regime "
            f"Winner on {(both_m['m'] == both_m['w']).mean():.0%} of days.")
        fig_mq = go.Figure()
        fig_mq.add_trace(go.Scatter(x=mq.index, y=mq, name="GDP/CPI quad", line_shape="hv",
                                    line=dict(color="#2a7de1", width=1.5)))
        fig_mq.add_trace(go.Scatter(x=cal_q.index, y=cal_q, name="ETF_Bucketing calendar",
                                    line_shape="hv", line=dict(color="gray", width=1, dash="dot")))
        fig_mq.update_layout(height=240, margin=dict(t=20), legend=dict(orientation="h", y=1.15),
                             yaxis=dict(tickvals=[1, 2, 3, 4],
                                        ticktext=[f"{i + 1} {r}" for i, r in enumerate(REGIMES)]))
        st.plotly_chart(fig_mq, width="stretch")
    except Exception as err:
        st.info(f"Couldn't load GDP and CPI data right now ({type(err).__name__}: {err}).")

    # ---- 4. Optimizer ---------------------------------------------------------------------
    st.subheader("4. Optimizer")
    st.markdown(
        "**Version 2 of the model**, tested every way:\n"
        "- **Bucket sources:** your 20 stocks, sector ETFs (XLK, XLE, GLD, TLT and so on), or "
        "**walk-forward picks**: every January, getETF re-ranks your stocks and the ETFs using "
        "only the previous 5 years and keeps the 5 names that fit each quad best.\n"
        "- **Scoring:** the original BUY/SELL votes, **relative strength** (each bucket's return "
        "over 10, 20, 40 or 60 days minus the average of all four), or the GDP/CPI quad.\n"
        "- **Smoothing** of 1, 5, 10 or 20 days, holding the **top 1 or top 2** buckets.\n"
        "- **Extra filters:** " + "; ".join(f"*{k}*: {v.lower()}" for k, v in
                                           lab.OVERLAYS.items()) + ".\n\n"
        "Trades happen the day after each signal and pay 5 basis points; cash earns the T-bill "
        "rate. The bucket sources include your current 20 stocks, so that row has a hindsight "
        "head start; the ETF and walk-forward versions don't.")
    pick_from = st.radio(
        "Pick the winner from", ["Sector ETFs and walk-forward picks (no hindsight)",
                                 "Everything, including your 20 stocks (hindsight)"],
        key="lab_pick_from", horizontal=True,
        help="Your 20 stocks were chosen with getETF using data through 2026, which includes "
             "the 2019+ test years, so they'd win partly by peeking. They're always shown in "
             "the tables either way.")
    if st.button("Run the optimizer", type="primary") or st.session_state.get("lab_ran"):
        st.session_state["lab_ran"] = True
        res = run_lab(tuple((r, tuple(buckets[r])) for r in REGIMES),
                      allow_hindsight=pick_from.startswith("Everything"))
        if res["missing"]:
            st.warning("Ran without " + " and ".join(res["missing"]) + ".")
        td = res["today"]
        names = "; ".join(
            f"**{r}**: " + ", ".join(f"[{t}]({yahoo_url(t)})" for t in td["names"][r])
            for r in td["buckets"])
        st.success(f"**Today's pick** (signal from {td['date']:%b %d, %Y}): {names}. "
                   f"Invested: **{td['exposure']:.0%}** (the rest in cash).  \n"
                   f"Setup: {td['setup']}")

        st.write("**The winner vs the benchmarks.** 2010-2018 is where it was picked; 2019+ "
                 "is the real test.")
        summ = res["summary"]
        summ = pct_cols(summ, ["2010-2018 per year", "2019+ per year", "2019+ worst drop"])
        summ = num_cols(summ, ["2010-2018 Sharpe", "2019+ Sharpe"])
        st.dataframe(summ, hide_index=True, width="stretch")
        growth = 10000 * (1 + res["curves"].fillna(0)).cumprod()
        fig_o = go.Figure([go.Scatter(x=growth.index, y=growth[c], name=c,
                                      line=dict(width=2.2 if i == 0 else 1.3))
                           for i, c in enumerate(growth)])
        fig_o.add_vrect(x0=pd.Timestamp(res["test_start"]), x1=growth.index[-1], fillcolor="#2ca02c",
                        opacity=0.07, line_width=0, annotation_text="Unseen test years",
                        annotation_position="top left")
        fig_o.update_layout(height=420, yaxis_type="log", hovermode="x unified",
                            title="Growth of $10,000 (log scale)", margin=dict(t=40),
                            legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(fig_o, width="stretch")

        lk = res["luck"]
        st.write(f"**Luck test (2019+):** real Sharpe **{lk['real']:.2f}** vs "
                 f"{lk['avg_random']:.2f} on average when the same picks are moved to random "
                 f"dates; **{lk['share_as_good']:.0%}** of random versions did as well. "
                 + ("That's under 5%, so it looks like skill." if lk["share_as_good"] <= 0.05
                    else "That's over 5%, so luck can't be ruled out."))

        st.write(f"**By bucket source:** how the versions did on the unseen 2019+ years. Buy "
                 f"& hold QQQ's Sharpe there was {res['qqq_test_sharpe']:.2f}.")
        bs = num_cols(res["by_source"], ["Median 2010-2018 Sharpe", "Median 2019+ Sharpe",
                                         "Best 2019+ Sharpe"])
        st.dataframe(pct_cols(bs, ["Beat QQQ's 2019+ Sharpe"], plus=False), hide_index=True,
                     width="stretch")

        core = res["core"]
        st.write(f"**All {len(core)} versions, best on 2010-2018 first.** Does doing well "
                 f"before 2019 predict doing well after? Rank correlation: "
                 f"**{res['rho']:.2f}** (1 = perfectly, 0 = not at all, negative = the "
                 f"opposite).")
        core_show = core[["Setup", "Train Sharpe", "Train per year", "Test Sharpe",
                          "Test per year", "Test worst drop"]]
        core_show = num_cols(pct_cols(core_show, ["Train per year", "Test per year",
                                                  "Test worst drop"]),
                             ["Train Sharpe", "Test Sharpe"])
        st.dataframe(core_show, hide_index=True, width="stretch", height=380)

        st.write("**Extra filters added to the best version** (picked on 2010-2018 again)")
        ov = res["overlays"]
        ov_show = num_cols(pct_cols(pct_cols(ov, ["Train per year", "Test per year",
                                                  "Test worst drop"]),
                                    ["Average invested"], plus=False),
                           ["Train Sharpe", "Test Sharpe"])
        st.dataframe(ov_show, hide_index=True, width="stretch")

        st.write("**The simple version: hold all four buckets equally**, with and without "
                 "the gamma cut and volatility targeting (invest less when the portfolio has "
                 f"been swinging more than {lab.VOL_TARGET:.0%} a year over the past 20 days). "
                 "Nothing here was picked by the optimizer, so the 2019+ numbers aren't "
                 "inflated.")
        sp = res["simple"]
        sp_show = num_cols(pct_cols(pct_cols(sp, ["2010-2018 per year", "2019+ per year",
                                                  "2019+ worst drop"]),
                                    ["Average invested"], plus=False),
                           ["2010-2018 Sharpe", "2019+ Sharpe"])
        st.dataframe(sp_show, hide_index=True, width="stretch")

        wf = res["walk_forward"]
        if wf:
            yr = max(wf)
            st.write(f"**Walk-forward buckets for {yr}** (picked using {yr - 5}-{yr - 1} only)")
            st.dataframe(pd.DataFrame({r: pd.Series(wf[yr][r], dtype=str) for r in REGIMES})
                         .fillna(""), hide_index=True, width="stretch")
            with st.expander("Walk-forward buckets for every year"):
                st.dataframe(pd.DataFrame({y: {r: ", ".join(m[r]) for r in REGIMES}
                                           for y, m in sorted(wf.items())}).T
                             .rename_axis("Year").reset_index().astype({"Year": str}),
                             hide_index=True, width="stretch")
        st.info(
            "**How to read it.** Picking the best of 120+ versions makes the winner look "
            "better than it is, which is why only the 2019+ numbers count. GDP data is "
            "today's revised version, not what was known at the time. Gamma data starts in "
            "May 2011.")
    else:
        st.caption("Takes about a minute the first time (it downloads 20 years of prices for "
                   "about 40 tickers), then it's saved for 6 hours.")

    # ---- 5. Machine learning ----------------------------------------------------------------
    st.subheader("5. Machine-learning version")
    st.markdown(
        "A **gradient-boosting model** (scikit-learn) that tries to predict which bucket will "
        "beat the other three over the next month, from what was known each day: relative "
        "strength over 10, 20 and 60 days, recent volatility, the share of BUY votes, VIX vs "
        "VIX3M, dealer gamma and the GDP/CPI quad. It's **walk-forward**: every January it's "
        "retrained only on earlier years (with a one-month gap so no answer leaks in), then it "
        "holds the 2 buckets it likes best for that year. Every prediction it makes is on data "
        "it has never seen. Buckets are the walk-forward picks or the sector ETFs, never your "
        "current 20 stocks, so there's no hindsight.")
    if st.button("Train and test the model", type="primary") or st.session_state.get("ml_ran"):
        st.session_state["ml_ran"] = True
        ml = run_ml_lab(tuple((r, tuple(buckets[r])) for r in REGIMES))
        if ml["missing"]:
            st.warning("Ran without " + " and ".join(ml["missing"]) + ".")
        for ml_src, ml_pick in ml["picks"].items():
            ml_names = "; ".join(
                f"**{r}**: " + ", ".join(f"[{t}]({yahoo_url(t)})" for t in tks)
                for r, tks in ml_pick["buckets"].items())
            st.info(f"**The model's pick today ({ml_src})**, from "
                    f"{ml_pick['date']:%b %d, %Y}: {ml_names}")
        ml_fy = ml["first_year"]
        st.write(f"**Results.** Every number is out of sample; {ml_fy}-2018 and 2019+ are "
                 "shown separately so you can see if it held up.")
        ml_show = pct_cols(ml["summary"], [f"{ml_fy}-2018 per year", "2019+ per year",
                                           "2019+ worst drop"])
        st.dataframe(num_cols(ml_show, [f"{ml_fy}-2018 Sharpe", "2019+ Sharpe"]),
                     hide_index=True, width="stretch")
        ml_growth = 10000 * (1 + ml["curves"].fillna(0)).cumprod()
        fig_ml = go.Figure([go.Scatter(x=ml_growth.index, y=ml_growth[c], name=c,
                                       line=dict(width=2.2 if c.startswith("ML") else 1.2))
                            for c in ml_growth])
        fig_ml.add_vrect(x0=pd.Timestamp(ml["test_start"]), x1=ml_growth.index[-1],
                         fillcolor="#2ca02c", opacity=0.07, line_width=0)
        fig_ml.update_layout(height=400, yaxis_type="log", hovermode="x unified",
                             title="Growth of $10,000 (log scale)", margin=dict(t=40),
                             legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(fig_ml, width="stretch")
        for ml_src, ml_luck in ml["luck"].items():
            st.write(f"**Luck test, {ml_src} (2019+):** Sharpe **{ml_luck['real']:.2f}** vs "
                     f"{ml_luck['avg_random']:.2f} for the same picks moved to random dates; "
                     f"**{ml_luck['share_as_good']:.0%}** of random versions did as well. "
                     + ("Under 5%, so it looks like skill." if ml_luck["share_as_good"] <= 0.05
                        else "Over 5%, so luck can't be ruled out."))
        if len(ml["ic"]):
            st.write("**Did its predictions line up with what happened?** Average daily "
                     "correlation between its forecasts and the buckets' real next-month "
                     "results (0 = no skill; 0.05 or more is considered useful).")
            ml_ic = ml["ic"].pivot(index="Year", columns="Source",
                                   values="Avg daily correlation")
            fig_ic = go.Figure([go.Bar(x=ml_ic.index.astype(str), y=ml_ic[c], name=c)
                                for c in ml_ic])
            fig_ic.update_layout(height=300, barmode="group", margin=dict(t=20),
                                 legend=dict(orientation="h", y=-0.2))
            st.plotly_chart(fig_ic, width="stretch")
        st.info("**How to read it.** Machine-learning models find patterns in noise easily, "
                "so the 2019+ numbers and the luck test are the ones that count. Section 6 "
                "runs a much bigger version of this on every signal on the site.")
    else:
        st.caption("Takes about a minute the first time, then it's saved for 6 hours.")

    # ---- 6. ML everything (built every night by ml_lab.py) ----------------------------------
    ml_tab.render(yahoo_url)
