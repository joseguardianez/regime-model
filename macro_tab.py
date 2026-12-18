"""
Macro tab: top-down vs bottom-up, build-your-own GDP, and the Monte Carlo quad forecast
(the class 137A method). Math in macro_lab.py.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data_sources as ds
import lab
import macro_lab as ml

REGIMES = ml.REGIMES


@st.cache_data(ttl=6 * 60 * 60, show_spinner="Loading OECD and FRED data...")
def load_inputs():
    """OECD CLI/BCI/CCI and FRED series from the repo copies (refreshed by the daily job).
    If a copy is missing or stale, try the source directly. Returns (oecd, fred, notes)."""
    notes = []
    oecd = ds.load_oecd().dropna(how="all")
    stale = oecd.empty or (pd.Timestamp.today() - oecd.index[-1]).days > 75
    if stale:
        try:
            oecd = ds.fetch_oecd().combine_first(oecd) if len(oecd) else ds.fetch_oecd()
        except Exception as err:
            notes.append(f"OECD didn't respond ({type(err).__name__})")
    fred = ds.load_fred_extra()
    for sid in ds.FRED_EXTRA:
        s = fred.get(sid)
        if s is None or (pd.Timestamp.today() - s.index[-1]).days > 120:
            try:
                fred[sid] = lab.fetch_fred(sid)
            except Exception:
                if s is None:
                    notes.append(f"no {sid} data")
    if "CPIAUCSL" not in fred:
        fred["CPIAUCSL"] = lab.saved_macro()[1]
        notes.append("CPI from the saved 2000+ copy")
    return oecd, fred, notes


@st.cache_data(ttl=24 * 60 * 60, show_spinner="Downloading from FRED...")
def load_fred_one(series_id):
    return lab.fetch_fred(series_id)


@st.cache_data(ttl=6 * 60 * 60, show_spinner="Running the Monte Carlo...")
def run_forecast(parts_items, cpi_items, cycle, horizon, runs, seed):
    parts = {k: pd.Series(dict(v)) for k, v in parts_items}
    cpi = pd.Series(dict(cpi_items))
    return ml.forecast_quads(parts, cpi, cycle=cycle, horizon=horizon, runs=runs, seed=seed)


def as_items(s):
    return tuple(s.dropna().items())


def quad_label(q):
    return f"{int(q)} {REGIMES[int(q) - 1]}"


def render(winner_num, asset_px, asset_name, load_macro_inputs, colors):
    st.markdown(
        "The economy from the top down, next to your 20-stock vote from the bottom up, plus the "
        "class 137A forecast: how likely each quad is over the next 3 years.")
    oecd, fred, notes = load_inputs()
    if notes:
        st.caption("Note: " + "; ".join(notes) + ".")
    if oecd.empty:
        st.warning("No OECD data yet. The daily job saves it to the repo after its first run.")
        return
    gplus = ml.gdp_plus(oecd).loc[ml.HISTORY_START:]
    cpi_lvl_m = fred["CPIAUCSL"].resample("MS").last()
    cpi = ml.cpi_yoy(fred["CPIAUCSL"]).loc[ml.HISTORY_START:]
    gaps = cpi_lvl_m[cpi_lvl_m.isna()].index
    if len(gaps):
        st.caption("CPI was never published for " + ", ".join(f"{d:%B %Y}" for d in gaps)
                   + " (government shutdown), so inflation for that month and the same month a "
                     "year later is filled in halfway between the months around it.")
    idx = winner_num.dropna().index

    # ==================================================================================
    st.subheader("1. Top-down vs bottom-up")
    src = st.radio("Top-down quad from",
                   ["OECD GDP+ and CPI, monthly (class 137A method)",
                    "Real GDP and CPI (the Lab's method)"], key="macro_src", horizontal=True)
    if src.startswith("OECD"):
        top_m = ml.quads_from(gplus, cpi)
        top = ml.to_daily(top_m, idx)
        how = ("GDP+ (average of the OECD's CLI, BCI and CCI) and CPI inflation each month: "
               "up or down from the month before. Each month counts from the middle of the "
               "next month, about when it's published.")
    else:
        gdp, cpi_lvl, note = load_macro_inputs()
        top, _ = lab.macro_quads(gdp, cpi_lvl, idx)
        how = ("Real GDP growth and CPI inflation (year over year), speeding up or slowing, "
               "from the day each number was published." + (f" {note}" if note else ""))
    res = ml.agreement(top, winner_num, asset_px)
    both = res["both"]
    if both.empty:
        st.info("No overlap between the two yet.")
    else:
        today = both.index[-1]
        t_q, b_q = int(both["top"].iloc[-1]), int(both["bottom"].iloc[-1])
        c1, c2, c3 = st.columns(3)
        c1.metric("Top-down (economy)", quad_label(t_q))
        c2.metric("Bottom-up (your 20 stocks)", quad_label(b_q))
        c3.metric("Agree on", f"{res['share']:.0%} of days",
                  "agree today" if t_q == b_q else "disagree today",
                  delta_color="normal" if t_q == b_q else "inverse")
        st.caption(how + f" Compared on {len(both):,} trading days through {today:%b %d, %Y}.")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=both.index, y=both["top"], name="Top-down", line_shape="hv",
                                 line=dict(color="#2a7de1", width=2)))
        fig.add_trace(go.Scatter(x=both.index, y=both["bottom"], name="Bottom-up (stock vote)",
                                 line_shape="hv", line=dict(color="#ff7f0e", width=1, dash="dot")))
        fig.update_layout(height=260, margin=dict(t=20), legend=dict(orientation="h", y=1.15),
                          yaxis=dict(tickvals=[1, 2, 3, 4],
                                     ticktext=[quad_label(q) for q in range(1, 5)]))
        st.plotly_chart(fig, width="stretch")
        c1, c2 = st.columns(2)
        with c1:
            st.write("**Share of days** (rows: economy, columns: stock vote)")
            st.dataframe(res["table"].map(lambda x: f"{x:.0%}"), width="stretch")
        with c2:
            st.write(f"**What {asset_name} did next**")
            fw = res["forward"].copy()
            fw["Avg next 20 days"] = fw["Avg next 20 days"].map(
                lambda x: "" if pd.isna(x) else f"{x:+.1%}")
            fw["% of times it rose"] = fw["% of times it rose"].map(
                lambda x: "" if pd.isna(x) else f"{x:.0%}")
            st.dataframe(fw, hide_index=True, width="stretch")

    # ==================================================================================
    st.subheader("2. Build your own GDP")
    st.markdown(
        "Dr. N's \"fake GDP\": mix monthly FRED series that move with the economy. Each one is "
        "turned into an index that starts at **1** and moves by its own % change every month "
        "(1 × (1 + % change) × (1 + % change) ...), then the indexes are averaged.")
    c1, c2 = st.columns([3, 1])
    picks = c1.multiselect("FRED series", list(ds.FRED_EXTRA)[:-1],
                           default=ml.FAKE_GDP, key="mix_pick",
                           format_func=lambda s: f"{s}: {ds.FRED_EXTRA[s]}")
    extra = c2.text_input("Add FRED IDs", key="mix_extra", placeholder="e.g. INDPRO, RSAFS",
                          help="Any FRED series ID, separated by commas. Daily, weekly or "
                               "quarterly series are turned into monthly averages.")
    series, missing = {}, []
    for sid in picks:
        if sid in fred:
            series[sid] = fred[sid]
        else:
            missing.append(sid)
    for sid in [x.strip().upper() for x in extra.split(",") if x.strip()]:
        try:
            series[sid] = load_fred_one(sid)
        except Exception:
            missing.append(sid)
    if missing:
        st.warning("Couldn't load " + ", ".join(missing) + " from FRED.")
    mix = None
    if series:
        first = max(s.dropna().index[0] for s in series.values())
        start = st.slider("Start the index at", min_value=first.year, max_value=2020,
                          value=max(first.year, 2000), key="mix_start")
        reb = ml.rebase(series, f"{start}-01-01")
        if reb.empty:
            st.info("Those series don't overlap.")
        else:
            mix = ml.mix(reb)
            fig = go.Figure()
            for c in reb:
                fig.add_trace(go.Scatter(x=reb.index, y=reb[c], name=c, line=dict(width=1),
                                         opacity=0.6))
            fig.add_trace(go.Scatter(x=mix.index, y=mix, name="Your GDP mix",
                                     line=dict(color="black", width=2.5)))
            gdp = load_macro_inputs()[0]
            g = gdp.loc[reb.index[0]:]
            if len(g) > 2:
                g = g / g.iloc[0]
                fig.add_trace(go.Scatter(x=g.index, y=g, name="Real GDP (GDPC1)",
                                         line=dict(color="#d62728", width=2, dash="dash")))
            fig.update_layout(height=380, yaxis_type="log", hovermode="x unified",
                              margin=dict(t=20), legend=dict(orientation="h", y=1.12),
                              yaxis_title=f"Index ({reb.index[0]:%b %Y} = 1, log scale)")
            st.plotly_chart(fig, width="stretch")
            # Growth check against real GDP
            mq = mix.resample("QS").mean()
            gq = gdp.resample("QS").last()
            both_g = pd.DataFrame({"mix": ml.yoy(mq, 4), "gdp": ml.yoy(gq, 4)}).dropna()
            if len(both_g) > 8:
                corr = both_g["mix"].corr(both_g["gdp"])
                st.caption(
                    f"Year-over-year growth of your mix vs real GDP, by quarter: correlation "
                    f"**{corr:.2f}** over {len(both_g)} quarters (1 = they move in step). "
                    f"Latest: mix **{both_g['mix'].iloc[-1]:+.1f}%**, real GDP "
                    f"**{both_g['gdp'].iloc[-1]:+.1f}%** "
                    f"(Q{(both_g.index[-1].month - 1) // 3 + 1} {both_g.index[-1].year}). The mix "
                    f"runs through {mix.index[-1]:%b %Y}, the last month every series has.")
            mix_q = ml.quads_from(mix, cpi)
            if len(mix_q):
                st.caption(f"Quad from your mix and CPI for {mix_q.index[-1]:%b %Y}: "
                           f"**{quad_label(mix_q.iloc[-1])}**.")
            st.download_button("Download your GDP mix CSV",
                               reb.assign(**{"Your GDP mix": mix}).round(5)
                               .to_csv(index_label="Month"), "gdp_mix.csv", "text/csv")

    # ==================================================================================
    st.subheader("3. Quad forecast (Monte Carlo)")
    st.markdown(
        "The class 137A method: forecast growth and CPI inflation 36 months ahead with a trend "
        "and a repeating cycle (Excel's FORECAST.ETS), shake each forecast with a random "
        "Brownian factor, and run it many times. The odds of each quad = how often it came up.")
    c1, c2, c3, c4 = st.columns(4)
    growth_src = c1.radio("Growth measure", ["GDP+ (OECD)", "Your GDP mix"], key="fc_growth",
                          disabled=mix is None,
                          help="Your GDP mix comes from section 2.")
    cycle = c2.number_input("Cycle length (months)", 0, 150, ml.CLASS_CYCLE, key="fc_cycle",
                            help="67 is what Excel's FORECAST.ETS.SEASONALITY found on GDP+ in "
                                 "the class sheet. 0 = trend only.")
    runs = c3.select_slider("Runs", [200, 500, 1000, 2000, 5000], 1000, key="fc_runs")
    seed = c4.number_input("Random seed", 0, 9999, 7, key="fc_seed",
                           help="Same seed = same random draws. Change it to see how much the "
                                "answer moves by chance.")
    if growth_src == "Your GDP mix" and mix is not None:
        parts = {"MIX": mix}
    else:
        parts = {k: oecd[k].loc[ml.HISTORY_START:] for k in ("CLI", "BCI", "CCI")}
    fc = run_forecast(tuple((k, as_items(v)) for k, v in parts.items()), as_items(cpi),
                      int(cycle), 36, int(runs), int(seed))
    odds = fc["odds"]
    src_txt = ("your GDP mix (" + ", ".join(series) + ")" if "MIX" in parts
               else "OECD CLI, BCI and CCI")
    st.caption(f"Real data through **{fc['last']:%b %Y}**, the last month both growth and CPI "
               f"have (growth: {src_txt}; inflation: FRED CPIAUCSL). Forecast "
               f"{odds.index[0]:%b %Y} - {odds.index[-1]:%b %Y}, {fc['runs']:,} runs.")

    hist = fc["hist_quads"].iloc[-24:]
    fig = go.Figure()
    for i, r in enumerate(REGIMES):
        fig.add_trace(go.Bar(x=odds.index, y=odds[r], name=r, marker_color=colors[r]))
        h = (hist == i + 1).astype(float)
        fig.add_trace(go.Bar(x=hist.index, y=h, name=f"{r} (actual)", marker_color=colors[r],
                             marker_pattern_shape="/", opacity=0.55, showlegend=False))
    fig.add_vline(x=fc["last"] + pd.Timedelta(days=15), line_dash="dash", line_color="black")
    fig.add_annotation(x=fc["last"], y=1.07, text="actual ← | → forecast", showarrow=False,
                       xanchor="center")
    fig.update_layout(barmode="stack", height=420, margin=dict(t=40),
                      yaxis=dict(tickformat=".0%", range=[0, 1.12], title="Share of runs"),
                      legend=dict(orientation="h", y=-0.12), bargap=0.05,
                      title="Sequence probability: odds of each quad by month")
    st.plotly_chart(fig, width="stretch")

    seq = ml.sequence_summary(odds, fc["modal"])
    seq["Average odds"] = seq["Average odds"].map(lambda x: f"{x:.0%}")
    st.write("**Most likely sequence**")
    st.dataframe(seq, hide_index=True, width="stretch")

    with st.expander("Growth and inflation paths (middle 80% of runs)"):
        for name, path, hist_s, unit in (("Growth measure", fc["growth_path"], fc["growth_hist"], ""),
                                         ("CPI inflation", fc["cpi_path"], fc["cpi_hist"], " %")):
            p10, p50, p90 = np.percentile(path, [10, 50, 90], axis=0)
            f = go.Figure()
            h = hist_s.iloc[-60:]
            f.add_trace(go.Scatter(x=h.index, y=h, name="Actual", line=dict(color="black")))
            f.add_trace(go.Scatter(x=odds.index, y=p90, line=dict(width=0), showlegend=False))
            f.add_trace(go.Scatter(x=odds.index, y=p10, fill="tonexty", line=dict(width=0),
                                   fillcolor="rgba(42,125,225,0.2)", name="10th-90th percentile"))
            f.add_trace(go.Scatter(x=odds.index, y=p50, name="Median run",
                                   line=dict(color="#2a7de1", dash="dash")))
            f.update_layout(height=280, margin=dict(t=30), title=name + unit,
                            legend=dict(orientation="h", y=-0.2))
            st.plotly_chart(f, width="stretch")
        fits = pd.DataFrame({k: {"Level smoothing (alpha)": v["alpha"],
                                 "Trend smoothing (beta)": v["beta"],
                                 "Cycle smoothing (gamma)": v["gamma"],
                                 "Cycle (months)": v["m"],
                                 "Fit error (RMSE)": round(v["rmse"], 4),
                                 "Brownian drift": fc["shocks"][k]["drift"],
                                 "Brownian sd": fc["shocks"][k]["sd"]}
                             for k, v in fc["fits"].items()}).T
        st.dataframe(fits, width="stretch")
    out = odds.copy()
    out["Most likely"] = fc["modal"]
    st.download_button("Download the forecast CSV", out.round(4).to_csv(index_label="Month"),
                       "quad_forecast.csv", "text/csv")
    st.info(
        "**How to read it.** Each bar is the share of the runs that landed in each quad that "
        "month. As in the spreadsheet, each run gets one random draw per series, so the odds "
        "show how sure the trend-and-cycle model is, not every way the economy could go. Excel's "
        "FORECAST.ETS is replaced here by the same kind of model (Holt-Winters exponential "
        "smoothing), so some months can differ from the class sheet. Change the seed to see "
        "which months flip by chance.")
