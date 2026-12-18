"""The Options tab: dealer gamma by strike, gamma flip and walls, 3D gamma surface, strike x
expiration heatmap, volatility smile/surface/skew, VIX gamma, volume-profile levels and the
pre-market plan. Runs as a fragment, so changing anything here reruns only this tab."""
import json
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import lab
import options_lab as ol

HERE = os.path.dirname(os.path.abspath(__file__))
SCOPES = {"All (next 45 days)": None, "Same day / nearest only": 0, "This week (7 days)": 7,
          "This month (31 days)": 31}
RED, GREEN, BLUE, GREY, ORANGE = "#d62728", "#2ca02c", "#1f77b4", "#7f7f7f", "#ff7f0e"


@st.cache_data(ttl=10 * 60, show_spinner="Downloading the option chain from Yahoo Finance...")
def load_options(ticker):
    max_exp = 20 if ticker in ("^SPX", "^NDX") else 24
    chain, info = ol.fetch_chain(ticker, max_days=45, max_expirations=max_exp)
    return ol.prepare(chain, info), info


@st.cache_data(ttl=10 * 60, show_spinner="Downloading 5-minute bars...")
def load_bars(ticker):
    return ol.fetch_bars(ticker, days=10)


def read_json(name):
    p = os.path.join(HERE, name)
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return None


def read_csv(name, **kw):
    p = os.path.join(HERE, name)
    return pd.read_csv(p, **kw) if os.path.exists(p) else None


def scope_filter(c, scope_days):
    if scope_days is None:
        return c
    if scope_days == 0:
        first = c["days"].min()
        return c[c["days"] == first]
    return c[c["days"] <= scope_days]


def hline(fig, y, text, color, dash="dash", row=None, col=None):
    if y is None or not np.isfinite(y):
        return
    kw = dict(row=row, col=col) if row else {}
    fig.add_hline(y=y, line_dash=dash, line_color=color, line_width=1.2,
                  annotation_text=text, annotation_position="top left",
                  annotation_font_size=11, annotation_font_color=color, **kw)


def upcoming_expirations(n_days=3):
    today = pd.Timestamp.now(tz="America/New_York").normalize().tz_localize(None)
    cal = lab.expiration_calendar(today.year, today.year + 1)
    soon = cal[(cal["Date"] >= today) & (cal["Date"] <= today + pd.Timedelta(days=n_days + 2))]
    return [(f"{d:%a %b %d}", e) for d, e in zip(soon["Date"], soon["Event"])]


@st.fragment
def render(yahoo_url):
    st.markdown(
        "Everything a gamma trader looks at, from **free Yahoo Finance option chains**: where "
        "dealers' hedging can push or hold price (**dealer gamma, GEX**), the price where "
        "their gamma flips from positive to negative, the biggest call and put strikes "
        "(**walls**), how implied volatility is shaped (**smile, skew, surface**), VIX options, "
        "and **volume-profile** levels. Changing anything here only reruns this tab.")
    st.info("**Real vs estimated.** Real market data: prices, open interest, volume, implied "
            "volatility (from real option prices), the call and put walls (most open interest) "
            "and the volume-profile levels. **Estimates:** anything with dealer gamma in it (gamma "
            "here, the gamma flip, the 3D surface and the gamma heatmap), because nobody "
            "publishes which side of each trade dealers are on. Paid tools like the one in the "
            "video estimate that too.")
    with st.expander("How to read dealer gamma (30 seconds)"):
        st.markdown(
            "- Options dealers hedge to stay neutral. When their **gamma is positive** they sell "
            "rallies and buy dips, which **dampens** moves. When it's **negative** they buy "
            "rallies and sell dips, which **amplifies** moves.\n"
            "- **GEX** = dollars of stock dealers would trade for a 1% move: "
            "$\\Gamma \\times \\text{open interest} \\times 100 \\times S^2 \\times 1\\%$, "
            "counted positive for calls and negative for puts (the usual public assumption: "
            "customers buy puts and sell calls; real dealer positions aren't public).\n"
            "- **Gamma flip**: the price where total dealer gamma crosses zero. **Call wall / "
            "put wall**: the strikes above and below price with the most call or put contracts "
            "open, often resistance and support.\n"
            "- Your Lab found that negative gamma came with much bigger swings (about 30% vs 17% "
            "a year) but didn't reliably predict direction.")

    plan = (read_json("status.json") or {}).get("plan")
    if plan and plan.get("valid") and plan.get("lines"):
        st.subheader(f"Today's plan ({plan.get('date', '')}, made {plan.get('made', '')})")
        st.caption("Written by the daily job from Yahoo's option chains once open interest is "
                   "published, and emailed to you.")
        cols = st.columns(len(plan["lines"]))
        for col, (t, lines) in zip(cols, plan["lines"].items()):
            with col:
                st.markdown(f"**{t}**")
                st.markdown("\n".join(f"- {x}" for x in lines))

    c1, c2, c3 = st.columns([1.2, 1.4, 1])
    ticker = c1.selectbox("Underlying", ol.CHOICES, index=1, key="opt_ticker",
                          accept_new_options=True,
                          help="SPY, QQQ, the S&P 500 index (^SPX), Nasdaq 100 (^NDX), IWM, VIX, "
                               "or type any ticker with listed options.")
    ticker = (ticker or "QQQ").strip().upper()
    scope_name = c2.radio("Expirations", list(SCOPES), key="opt_scope", horizontal=False)
    scope_days = SCOPES[scope_name]
    if c3.button("Refresh option data", key="opt_refresh"):
        load_options.clear()
        load_bars.clear()

    try:
        c_all, info = load_options(ticker)
    except Exception as err:
        st.error(f"Couldn't load options for {ticker}: {err}")
        return
    if c_all.empty:
        st.error(f"No usable options for {ticker}.")
        return
    spot = info["spot"]
    nd = 0 if spot > 1000 else 2
    c = scope_filter(c_all, scope_days)
    lv = ol.key_levels(c_all, info)
    lv_scope = ol.key_levels(c, info)
    has_oi = lv["oi_ok"]
    if not has_oi:
        st.warning(f"Yahoo is showing **zero open interest** for {ticker} right now (it does "
                   "this outside market hours, usually until the open), so dealer gamma, the "
                   "gamma flip and the walls can't be calculated. Volatility and volume levels "
                   "below are still real. Last saved gamma levels:")
        saved = read_csv("levels_history.csv")
        if saved is not None and (saved["ticker"] == ticker).any():
            last = saved[saved["ticker"] == ticker].sort_values("date").tail(5)
            st.dataframe(last[["date", "spot", "flip", "call_wall", "put_wall",
                               "gamma_at_spot_bn"]].rename(columns={
                "date": "Date", "spot": "Price", "flip": "Gamma flip", "call_wall": "Call wall",
                "put_wall": "Put wall", "gamma_at_spot_bn": "Gamma at price ($bn)"}),
                hide_index=True, width="stretch")
        else:
            st.caption("None saved yet; the daily job saves them each trading day.")
    st.caption(f"[{ticker} on Yahoo Finance ↗]({yahoo_url(ticker)}) · price {spot:,.{nd}f} "
               f"(last close/quote) · chain downloaded {info['asof']:%b %d %H:%M} New York time · "
               f"{c_all['expiration'].nunique()} expirations, {len(c_all):,} contracts. Yahoo "
               "quotes can be delayed; open interest updates once a day.")

    # ---- Volume profile (ETF bars for indexes) ----------------------------------------------
    bar_ticker = ol.INDEX_ETF.get(ticker, ticker)
    vp, bars, scale = {}, None, 1.0
    if ticker != "^VIX":
        try:
            bars = load_bars(bar_ticker)
            if bar_ticker != ticker and len(bars):
                scale = spot / float(bars["Close"].iloc[-1])
            vp = ol.session_levels(bars)
        except Exception:
            bars = None

    # ---- Key numbers ----------------------------------------------------------------------
    st.subheader(f"1. Key levels for {ticker}")
    m = st.columns(6)
    m[0].metric("Price", f"{spot:,.{nd}f}")
    if not has_oi:
        m[1].metric("Dealer gamma here", "n/a", "no open interest yet", delta_color="off")
        m[2].metric("30-day ATM volatility", f"{lv['atm_iv_30d']:.1%}"
                    if np.isfinite(lv["atm_iv_30d"]) else "n/a")
        m[3].metric("1-day expected move", f"±{lv['day_move']:,.{nd}f}"
                    if np.isfinite(lv["day_move"]) else "n/a")
    else:
        m[1].metric("Dealer gamma (estimate)", "positive" if lv["positive_gamma"] else "negative",
                    f"${lv['gamma_at_spot_bn']:+.2f}bn per 1%", delta_color="off")
        m[2].metric("Gamma flip (estimate)", "none nearby" if lv["flip"] is None
                    else f"{lv['flip']:,.{nd}f}",
                    None if lv["flip"] is None else f"{lv['flip'] / spot - 1:+.1%} from price",
                    delta_color="off")
        m[3].metric("Call wall (most call OI)", f"{lv['call_wall_above']:,.{nd}f}"
                    if lv["call_wall_above"] else "n/a",
                    f"{lv['call_wall_oi']:,} contracts" if lv["call_wall_above"] else None,
                    delta_color="off")
        m[4].metric("Put wall (most put OI)", f"{lv['put_wall_below']:,.{nd}f}"
                    if lv["put_wall_below"] else "n/a",
                    f"{lv['put_wall_oi']:,} contracts" if lv["put_wall_below"] else None,
                    delta_color="off")
        m[5].metric("1-day expected move", f"±{lv['day_move']:,.{nd}f}"
                    if np.isfinite(lv["day_move"]) else "n/a",
                    f"±{lv['day_move'] / spot:.1%}" if np.isfinite(lv["day_move"]) else None,
                    delta_color="off")

    vix_lv = None
    if ticker != "^VIX":
        try:
            vc, vinfo = load_options("^VIX")
            vix_lv = ol.key_levels(vc, vinfo)
        except Exception:
            vix_lv = None
    lines = ol.plan_lines(lv, vp, vix_lv, upcoming_expirations(), scale)
    st.markdown("**Levels to watch right now**\n" + "\n".join(f"- {x}" for x in lines))
    st.caption("Each line comes straight from the levels below: where price sits against the "
               "gamma flip, the call and put walls and the busiest volume prices, and which "
               "expirations are coming up.")

    # ---- Levels chart ----------------------------------------------------------------------
    if bars is not None and len(bars):
        days = ol.sessions(bars)[-2:]
        b = bars[bars.index.normalize().isin(days)].copy()
        for col in ("Open", "High", "Low", "Close"):
            b[col] = b[col] * scale
        fig = make_subplots(rows=1, cols=1)
        fig.add_trace(go.Candlestick(x=b.index, open=b["Open"], high=b["High"], low=b["Low"],
                                     close=b["Close"], name=ticker, showlegend=False), 1, 1)
        hline(fig, lv["flip"], "Gamma flip (est.)", ORANGE, row=1, col=1)
        hline(fig, lv["call_wall_above"], "Call wall (OI)", GREEN, row=1, col=1)
        hline(fig, lv["put_wall_below"], "Put wall (OI)", RED, row=1, col=1)
        if vp.get("prev"):
            p = vp["prev"]
            hline(fig, p["vah"] * scale, "VAH", BLUE, "dot", 1, 1)
            hline(fig, p["val"] * scale, "VAL", BLUE, "dot", 1, 1)
            hline(fig, p["poc"] * scale, "POC", BLUE, "solid", 1, 1)
        lo_ = min([float(b["Low"].min())] + [x for x in (lv["put_wall_below"],) if x]) * 0.998
        hi_ = max([float(b["High"].max())] + [x for x in (lv["call_wall_above"],) if x]) * 1.002
        fig.update_yaxes(range=[lo_, hi_], row=1, col=1)
        fig.update_xaxes(rangebreaks=[dict(bounds=[16, 9.5], pattern="hour"),
                                      dict(bounds=["sat", "mon"])], rangeslider_visible=False)
        fig.update_layout(height=480, margin=dict(t=30, b=10),
                          title=f"Last two sessions (5-minute bars"
                                + (f" of {bar_ticker} scaled to {ticker}" if scale != 1 else "")
                                + ") with today's levels")
        st.plotly_chart(fig, width="stretch")
        st.caption("VAH/VAL/POC = the previous session's value area high/low (where 70% of "
                   "volume traded) and busiest price. Order flow (like his footprint chart) "
                   "needs paid tick-by-tick data, so it isn't shown.")

    rng = 0.08 if ticker == "^VIX" else 0.05
    if not has_oi:
        st.info("Sections 2–4 (open interest and gamma by strike, gamma surface, heatmap) need "
                "open interest and "
                "will fill in once Yahoo publishes it.")
    else:
        # ---- Gamma by strike --------------------------------------------------------------------
        st.subheader("2. Open interest and gamma by strike")
        a1, a2, a3 = st.columns(3)
        show = a1.radio("Show", ["Open interest (contracts)", "Today's volume (contracts)",
                                 "Dealer gamma ($, estimate)"], key="opt_show", horizontal=False)
        rng = a2.slider("Strikes within ± % of price", 1, 25 if ticker == "^VIX" else 15,
                        8 if ticker == "^VIX" else 5, key="opt_rng") / 100
        split = a3.checkbox("Split calls and puts", True, key="opt_split")
        bs = ol.by_strike(c, spot * (1 - rng), spot * (1 + rng))
        if bs.empty:
            st.info("No strikes in that range.")
        else:
            key = {"Dealer gamma ($, estimate)": "gex", "Open interest (contracts)": "openInterest",
                   "Today's volume (contracts)": "volume"}[show]
            if key == "gex":
                div, unit = ol.money_units(bs[["gex_call", "gex_put"]].to_numpy().ravel())
            else:
                div, unit = 1.0, "contracts"
            calls = bs[f"{key}_call"] / div
            puts = (bs[f"{key}_put"] / div) * (1 if key == "gex" else -1)
            fig = go.Figure()
            if split:
                fig.add_trace(go.Bar(y=bs.index, x=calls, orientation="h", name="Calls",
                                     marker_color=GREEN))
                fig.add_trace(go.Bar(y=bs.index, x=puts, orientation="h", name="Puts",
                                     marker_color=RED))
            else:
                net = calls + puts
                fig.add_trace(go.Bar(y=bs.index, x=net, orientation="h", name="Net",
                                     marker_color=np.where(net >= 0, GREEN, RED)))
            fig.add_hline(y=spot, line_color="black", line_width=1.5,
                          annotation_text=f"Price {spot:,.{nd}f}", annotation_position="bottom right")
            if lv_scope["flip"]:
                fig.add_hline(y=lv_scope["flip"], line_color=ORANGE, line_dash="dash",
                              annotation_text="Gamma flip", annotation_position="top right")
            fig.update_layout(barmode="relative", height=620, margin=dict(t=30),
                              xaxis_title=f"{show.split(' (')[0]} ({unit})"
                                          + (" per 1% move" if key == "gex" else "")
                                          + ("; puts shown negative" if key != "gex" else ""),
                              yaxis_title="Strike", legend=dict(orientation="h", y=1.04),
                              title=f"{ticker}: {scope_name.lower()}")
            st.plotly_chart(fig, width="stretch")
            tot = bs["openInterest_call"] + bs["openInterest_put"]
            top = bs.reindex(tot.sort_values(ascending=False).index[:10])
            gdiv, gunit = ol.money_units(top["gex_net"].to_numpy())
            st.write("**Strikes with the most open interest**")
            st.dataframe(pd.DataFrame({
                "Strike": top.index,
                "Call open interest": top["openInterest_call"].astype(int),
                "Put open interest": top["openInterest_put"].astype(int),
                "Calls traded today": top["volume_call"].astype(int),
                "Puts traded today": top["volume_put"].astype(int),
                f"Net dealer gamma ({gunit}, estimate)": (top["gex_net"] / gdiv).round(2)}),
                hide_index=True, width="stretch")

        # ---- Gamma profile + 3D surface ----------------------------------------------------------
        st.subheader("3. Gamma profile and 3D gamma surface (estimates)")
        width = 0.4 if ticker == "^VIX" else 0.06
        prof = ol.gamma_profile(c, spot, width=width)
        pdiv, punit = ol.money_units(prof.to_numpy())
        fig = go.Figure(go.Scatter(x=prof.index, y=prof / pdiv, fill="tozeroy", name="Total gamma",
                                   line_color=BLUE))
        fig.add_vline(x=spot, line_color="black", annotation_text="Price")
        if lv_scope["flip"]:
            fig.add_vline(x=lv_scope["flip"], line_color=ORANGE, line_dash="dash",
                          annotation_text="Flip")
        fig.add_hline(y=0, line_color=GREY)
        fig.update_layout(height=320, margin=dict(t=30), xaxis_title=f"If {ticker} were at...",
                          yaxis_title=f"Total dealer gamma ({punit} per 1%)",
                          title="Total dealer gamma at other prices (same volatility)")
        st.plotly_chart(fig, width="stretch")
        surf = ol.gamma_surface(c, spot, width=width, n=41, days=10)
        fig3 = go.Figure(go.Surface(z=surf.to_numpy(), x=surf.columns.to_numpy(),
                                    y=surf.index.to_numpy(), colorscale="RdBu", cmid=0,
                                    colorbar=dict(title="$bn")))
        fig3.update_layout(height=560, margin=dict(t=30, l=0, r=0, b=0),
                           title="3D: total dealer gamma by price (x) and days from now (y). Expiring "
                                 "options drop out as days pass.",
                           scene=dict(xaxis_title="Price", yaxis_title="Days from now",
                                      zaxis_title="Gamma $bn per 1%"))
        st.plotly_chart(fig3, width="stretch")
        st.caption("Where the surface crosses zero is the gamma flip; watch how it moves as the "
                   "nearest expirations roll off (big ones are monthly and quarterly expirations).")

        # ---- Heatmap -----------------------------------------------------------------------------
        st.subheader("4. Heatmap: dealer gamma by strike and expiration (estimate)")
        hm = ol.gex_heatmap(c_all, spot, width=rng, max_exp=12)
        if not hm.empty:
            hdiv, hunit = ol.money_units(hm.to_numpy().ravel() * 1e6)
            z = hm.to_numpy() * 1e6 / hdiv
            lim = float(np.nanmax(np.abs(z))) or 1
            fig = go.Figure(go.Heatmap(z=z, x=[f"{d:%b %d}" for d in hm.columns],
                                       y=hm.index, colorscale="RdBu", zmin=-lim, zmax=lim,
                                       colorbar=dict(title=hunit),
                                       text=np.round(z, 2), texttemplate="%{text}",
                                       textfont_size=9))
            fig.add_hline(y=spot, line_color="black")
            fig.update_layout(height=640, margin=dict(t=30), xaxis_title="Expiration",
                              yaxis_title="Strike", title=f"{ticker}: net dealer gamma per 1% move")
            st.plotly_chart(fig, width="stretch")

    # ---- Volatility --------------------------------------------------------------------------
    st.subheader("5. Implied volatility: smile, term structure, skew and surface")
    ts = ol.term_structure(c_all)
    if len(ts):
        v1, v2 = st.columns(2)
        exps = list(ts["expiration"])
        default = [exps[0]] + ([exps[min(len(exps) - 1, 4)]] if len(exps) > 1 else []) + \
            ([exps[-1]] if len(exps) > 2 else [])
        pick = v1.multiselect("Expirations for the smile", exps, default=default,
                              format_func=lambda d: f"{d:%b %d} ({(d - pd.Timestamp.now().normalize()).days}d)",
                              key="opt_smile")
        fig = go.Figure()
        for e in pick:
            sm = ol.smile(c_all, e)
            sm = sm[(sm["moneyness"] > 1 - 2.5 * rng) & (sm["moneyness"] < 1 + 2.5 * rng)]
            fig.add_trace(go.Scatter(x=sm["strike"], y=sm["iv"] * 100, name=f"{e:%b %d}",
                                     mode="lines"))
        fig.add_vline(x=spot, line_color="black")
        fig.update_layout(height=360, margin=dict(t=30), xaxis_title="Strike",
                          yaxis_title="Implied volatility (%)", title="Volatility smile")
        v1.plotly_chart(fig, width="stretch")
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Scatter(x=ts["days"], y=ts["atm_iv"] * 100, name="At-the-money IV",
                                 mode="lines+markers"))
        fig.add_trace(go.Bar(x=ts["days"], y=ts["skew"] * 100, name="Put skew (25Δ put − call)",
                             opacity=0.4), secondary_y=True)
        fig.update_layout(height=360, margin=dict(t=30), title="Term structure and skew",
                          legend=dict(orientation="h", y=-0.25), xaxis_title="Days to expiration")
        fig.update_yaxes(title_text="IV (%)", secondary_y=False)
        fig.update_yaxes(title_text="Skew (vol points)", secondary_y=True)
        v2.plotly_chart(fig, width="stretch")
        st.caption("A rising line in the term structure (longer-dated options cost more) is "
                   "normal and calm; a falling one (short-dated more expensive) means near-term "
                   "fear. Higher put skew = more demand for crash protection.")
        surf_iv = ol.iv_surface(c_all)
        if not surf_iv.empty:
            fig = go.Figure(go.Surface(z=surf_iv.to_numpy() * 100, x=surf_iv.columns.to_numpy(),
                                       y=surf_iv.index.to_numpy(), colorscale="Plasma",
                                       colorbar=dict(title="IV %")))
            fig.update_layout(height=520, margin=dict(t=30, l=0, r=0, b=0),
                              title="3D implied-volatility surface",
                              scene=dict(xaxis_title="Strike ÷ forward",
                                         yaxis_title="Days to expiration", zaxis_title="IV %"))
            st.plotly_chart(fig, width="stretch")

    # ---- VIX gamma -----------------------------------------------------------------------------
    if ticker != "^VIX":
        st.subheader("6. VIX options gamma (estimate)")
        try:
            vc, vinfo = load_options("^VIX")
            if not ol.oi_ok(vc):
                raise RuntimeError("no VIX open interest yet")
            vb = ol.by_strike(vc, 8, 60)
            vdiv, vunit = ol.money_units(vb["gex_net"].to_numpy())
            fig = go.Figure(go.Bar(x=vb.index, y=vb["gex_net"] / vdiv,
                                   marker_color=np.where(vb["gex_net"] >= 0, GREEN, RED)))
            fig.add_vline(x=vinfo["spot"], line_color="black",
                          annotation_text=f"VIX {vinfo['spot']:.2f}")
            if vix_lv and vix_lv["max_neg_strike"]:
                fig.add_vline(x=vix_lv["max_neg_strike"], line_color=RED, line_dash="dash",
                              annotation_text="Most negative (est.)", annotation_position="bottom")
            fig.update_layout(height=320, margin=dict(t=30), xaxis_title="VIX strike",
                              yaxis_title=f"Net dealer gamma ({vunit})",
                              title="VIX: net dealer gamma by strike (all expirations)")
            st.plotly_chart(fig, width="stretch")
            vh = ol.gex_heatmap(vc, vinfo["spot"], width=0.8, max_exp=8)
            if not vh.empty:
                hdiv, hunit = ol.money_units(vh.to_numpy().ravel() * 1e6)
                z = vh.to_numpy() * 1e6 / hdiv
                lim = float(np.nanmax(np.abs(z))) or 1
                fig = go.Figure(go.Heatmap(z=z, x=[f"{d:%b %d}" for d in vh.columns], y=vh.index,
                                           colorscale="RdBu", zmin=-lim, zmax=lim,
                                           text=np.round(z, 2), texttemplate="%{text}",
                                           colorbar=dict(title=hunit)))
                fig.update_layout(height=460, margin=dict(t=30), xaxis_title="Expiration",
                                  yaxis_title="VIX strike", title="VIX heatmap")
                st.plotly_chart(fig, width="stretch")
            st.caption("VIX options are priced off VIX futures, so the forward for each "
                       "expiration comes from put-call parity, not the VIX index itself.")
        except Exception as err:
            st.info(f"VIX options gamma unavailable right now ({err}).")

    # ---- History from the daily job -------------------------------------------------------------
    st.subheader("7. History (saved by the daily job every morning)")
    hist = read_csv("levels_history.csv", parse_dates=["date"])
    if hist is None or hist.empty:
        st.info("The daily job starts saving these levels each weekday morning; charts appear "
                "after the first few days.")
    else:
        h = hist[hist["ticker"] == ticker].sort_values("date")
        if h.empty:
            st.info(f"No saved history for {ticker} (saved: "
                    f"{', '.join(sorted(hist['ticker'].unique()))}).")
        else:
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.6, 0.4],
                                vertical_spacing=0.05)
            for col_, name, color in (("spot", "Price", "black"), ("flip", "Gamma flip", ORANGE),
                                      ("call_wall", "Call wall", GREEN),
                                      ("put_wall", "Put wall", RED)):
                fig.add_trace(go.Scatter(x=h["date"], y=h[col_], name=name, mode="lines+markers",
                                         line_color=color), 1, 1)
            fig.add_trace(go.Bar(x=h["date"], y=h["gamma_at_spot_bn"], name="Gamma at price ($bn)",
                                 marker_color=np.where(h["gamma_at_spot_bn"] >= 0, GREEN, RED)),
                          2, 1)
            fig.update_layout(height=480, margin=dict(t=30), title=f"{ticker} levels each morning",
                              legend=dict(orientation="h", y=1.08))
            st.plotly_chart(fig, width="stretch")
        gh = read_csv("gex_history.csv", parse_dates=["date"])
        if gh is not None and not gh.empty:
            g2 = gh[gh["ticker"] == ticker]
            if g2["date"].nunique() >= 2:
                piv = g2.pivot_table(index="strike", columns="date", values="gex_net_m",
                                     aggfunc="sum").sort_index(ascending=False)
                lim = float(np.nanmax(np.abs(piv.to_numpy()))) or 1
                fig = go.Figure(go.Heatmap(z=piv.to_numpy(), x=piv.columns, y=piv.index,
                                           colorscale="RdBu", zmin=-lim, zmax=lim,
                                           colorbar=dict(title="$m")))
                if not h.empty:
                    fig.add_trace(go.Scatter(x=h["date"], y=h["spot"], mode="lines+markers",
                                             line_color="black", name="Price"))
                fig.update_layout(height=520, margin=dict(t=30),
                                  title=f"{ticker}: dealer gamma by strike over time")
                st.plotly_chart(fig, width="stretch")
    st.caption("Free data can't recreate his intraday tools exactly: Yahoo has no history of "
               "option chains (so these levels can't be backtested until the daily job has "
               "saved months of them), no live dealer positioning and no tick-by-tick order "
               "flow.")
