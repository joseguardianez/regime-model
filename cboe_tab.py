"""
Warning signals tab, part 2: Cboe options signals (the class Tactical flows), the
implied-correlation composite and the COR1M early warning.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import cboe
import data_sources as ds


@st.cache_data(ttl=6 * 60 * 60, show_spinner="Loading Cboe data...")
def load_cboe_data():
    """Saved closes from the repo (the daily job refreshes them). If the copy is more than
    4 days old, try Cboe directly. Returns (closes, note)."""
    saved = ds.load_cboe()
    age = (pd.Timestamp.today().normalize() - saved.index[-1]).days if len(saved) else 999
    if age <= 4:
        return saved, ""
    fresh = {}
    for tk in ds.CBOE_SERIES:
        try:
            fresh[tk] = ds.fetch_cboe(tk, timeout=(5, 20))
        except Exception:
            if not fresh:
                break                         # Cboe isn't answering; don't wait on the rest
    if fresh:
        live = pd.DataFrame(fresh)
        return (live.combine_first(saved) if len(saved) else live), ""
    if len(saved):
        return saved, f"Cboe didn't respond, so this uses the saved copy (through {saved.index[-1]:%b %d, %Y})."
    return saved, "No Cboe data yet: the daily job saves it to the repo after its first run."


def warning_now(closes, quad_now, threshold=0.0):
    """Today's COR1M Z-score 10'd if the early warning is on, else None."""
    if "COR1M" not in closes or quad_now not in (1, 2):
        return None
    z = cboe.z_10d(closes["COR1M"]).dropna()
    return float(z.iloc[-1]) if len(z) and z.iloc[-1] > threshold else None


def regime_runs(winner_num):
    """(start, end, quad) for each stretch of the same Regime Winner."""
    w = winner_num.dropna().astype(int)
    if w.empty:
        return []
    change = w.ne(w.shift()).cumsum()
    out = []
    for _, chunk in w.groupby(change):
        out.append((chunk.index[0], chunk.index[-1], int(chunk.iloc[0])))
    return out


def shade_regimes(fig, winner_num, colors, regimes, opacity=0.13):
    """Shade each stretch of the same regime. The first stretch goes in with add_vrect and the
    rest are copies of it added all at once: adding ~100 one by one is slow, because each
    add_vrect re-checks every shape already on the chart."""
    runs = regime_runs(winner_num)
    if not runs:
        return
    x0, x1, q = runs[0]
    fig.add_vrect(x0=x0, x1=x1, fillcolor=colors[regimes[q - 1]], opacity=opacity,
                  line_width=0, layer="below")
    first = fig.layout.shapes[-1].to_plotly_json()
    rest = [dict(first, x0=a, x1=b, fillcolor=colors[regimes[k - 1]]) for a, b, k in runs[1:]]
    fig.update_layout(shapes=list(fig.layout.shapes) + rest)


def render(winner_num, asset_px, sig_asset, lead_lag, lag_verdict, colors, regimes):
    st.divider()
    st.subheader("Options signals (Cboe)")
    st.markdown(
        "Cboe's implied-correlation and options-strategy indexes, run through the same two "
        "flows as the class **Tactical** tab: **RSI 10'd** = (21-day RSI − 50) / 5 and "
        "**Z-Score (5DMA) 10'd** = 5-day average of the 21-day z-score × 3. Both run from "
        "about −10 to +10. Whether each index moves **with** the market or **against** it "
        "is measured from its daily changes, not assumed.")
    closes, note = load_cboe_data()
    if note:
        st.caption(note)
    if closes.empty:
        return
    idx = asset_px.index
    w = winner_num.reindex(idx)
    last = w.last_valid_index()

    # ---- Early warning --------------------------------------------------------------------
    st.markdown("#### Early warning: correlation rising while the model says growth")
    thr = st.slider("Warn when COR1M's Z-score 10'd is above", -5.0, 8.0, 0.0, 0.5,
                    key="cor_thr",
                    help="0 is the class rule: the 5-day average z-score has turned positive. "
                         "Higher numbers wait for a bigger jump.")
    if "COR1M" in closes and closes["COR1M"].notna().sum() > 60:
        cor_z_full = cboe.z_10d(closes["COR1M"])
        cor_z = cor_z_full.reindex(cor_z_full.index.union(idx)).ffill(limit=3).reindex(idx)
        warn = cboe.early_warning(cor_z, w, thr)
        z_now = cor_z_full.iloc[-1]
        quad_now = int(w.loc[last])
        active = z_now > thr and quad_now in (1, 2)
        c1, c2, c3 = st.columns(3)
        c1.metric("COR1M", f"{closes['COR1M'].dropna().iloc[-1]:.2f}",
                  help=f"Cboe close on {closes['COR1M'].dropna().index[-1]:%b %d, %Y}")
        c2.metric("COR1M Z-score 10'd", f"{z_now:+.1f}")
        c3.metric("Stock vote today", f"{quad_now} {regimes[quad_now - 1]}")
        if active:
            st.error(f"**Early warning is ON.** Implied correlation is rising (Z-score 10'd "
                     f"{z_now:+.1f}) while the stock vote still says {regimes[quad_now - 1]}. "
                     "In past selloffs this showed up before the model switched to quad 3 or 4.")
        elif quad_now in (1, 2):
            st.success("No early warning: implied correlation isn't rising.")
        else:
            st.info(f"The stock vote already says {regimes[quad_now - 1]}, so this warning "
                    "is off (it only watches for trouble during quad 1 or 2).")
        events, base = cboe.warning_track_record(warn, w, asset_px)
        fwd = asset_px.shift(-20) / asset_px - 1
        if len(events):
            hit = events["Quad 3/4 followed"].mean()
            st.caption(
                f"Since {idx[0]:%b %Y} the warning switched on **{len(events)}** times. "
                f"After it did, {sig_asset} averaged **{events['Next 20 days'].mean():+.1%}** over "
                f"the next 20 trading days vs **{fwd.mean():+.1%}** on an average day, and the "
                f"stock vote reached quad 3 or 4 within 30 trading days **{hit:.0%}** of the "
                f"time (vs **{base:.0%}** from any quad 1-2 day). It's on "
                f"**{warn.mean():.0%}** of days, so expect false alarms.")
            with st.expander("Every time the warning switched on"):
                ev = events.copy()
                ev["Date"] = ev["Date"].dt.strftime("%Y-%m-%d")
                ev["Next 20 days"] = ev["Next 20 days"].map(
                    lambda x: "" if pd.isna(x) else f"{x:+.1%}")
                st.dataframe(ev.iloc[::-1], hide_index=True, width="stretch")
    else:
        st.info("No COR1M data available right now.")

    # ---- Flows chart ------------------------------------------------------------------------
    st.markdown("#### The flows, over the regime model")
    avail = [t for t in ds.CBOE_SERIES if t in closes and closes[t].notna().sum() > 60]
    c1, c2 = st.columns([3, 1])
    picks = c1.multiselect("Cboe indexes", avail,
                           default=[t for t in ("COR1M", "PUTY", "LTV") if t in avail],
                           format_func=lambda t: f"{t}: {ds.CBOE_SERIES[t][0]}", key="cboe_pick")
    flow_name = c2.radio("Flow", list(cboe.FLOWS), key="cboe_flow")
    kind = cboe.FLOWS[flow_name]
    show_comp = st.checkbox("Add the implied-correlation composite", value=True, key="cboe_comp")
    comp = cboe.composite(closes)
    flows = {t: cboe.flow(closes[t], kind) for t in picks}
    dirs = {t: cboe.direction(closes[t], asset_px.reindex(closes.index)) for t in avail}

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    shade_regimes(fig, w, colors, regimes)
    palette = ["#1f77b4", "#ff7f0e", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22"]
    for i, t in enumerate(picks):
        s = flows[t].reindex(flows[t].index.union(idx)).ffill(limit=3).reindex(idx)
        fig.add_trace(go.Scatter(x=idx, y=s, name=f"{t} ({cboe.direction_label(dirs[t])})",
                                 line=dict(width=1.3, color=palette[i % len(palette)])),
                      secondary_y=False)
    if show_comp and len(comp):
        cs = comp.reindex(comp.index.union(idx)).ffill(limit=3).reindex(idx)
        fig.add_trace(go.Scatter(x=idx, y=cs, name="Correlation composite",
                                 line=dict(width=2.2, color="#d62728")), secondary_y=False)
    fig.add_trace(go.Scatter(x=idx, y=asset_px, name=sig_asset, line=dict(color="black", width=1.6)),
                  secondary_y=True)
    fig.add_hline(y=0, line_dash="dash", line_color="gray", secondary_y=False)
    fig.update_yaxes(title_text=flow_name, range=[-11, 11], secondary_y=False)
    fig.update_yaxes(title_text=f"{sig_asset} price", secondary_y=True)
    fig.update_layout(height=460, hovermode="x unified", legend=dict(orientation="h", y=1.12),
                      xaxis=dict(rangeslider=dict(visible=True),
                                 range=[max(idx[0], idx[-1] - pd.DateOffset(years=2)), idx[-1]]),
                      margin=dict(t=50))
    st.plotly_chart(fig, width="stretch")
    st.caption("Showing the last 2 years: drag the slider under the chart to see back to "
               f"{idx[0]:%Y}. Background = the stock vote's Regime Winner: " + " · ".join(
        f"{r} ({colors[r]})" for r in regimes) + ". A series that moves against the market "
        "rising above 0 is a risk-off sign; one that moves with it falling below 0 is.")

    # ---- Scorecard ----------------------------------------------------------------------------
    rows = []
    fwd = asset_px.shift(-20) / asset_px - 1
    for t in avail:
        sign = 1 if dirs[t] > 0 else -1
        fl = cboe.flow(closes[t], kind)
        risk_on = (sign * fl).reindex(fl.index.union(idx)).ffill(limit=3).reindex(idx)
        corr = lead_lag(risk_on, asset_px)
        _, verdict = lag_verdict(corr)
        warn_flag = (risk_on < 0).astype(float).where(risk_on.notna())
        both = pd.DataFrame({"f": warn_flag, "r": fwd}).dropna()
        level = closes[t].reindex(closes[t].index.union(idx)).ffill(limit=3).reindex(idx)
        by_q = level.groupby(w).mean()
        flips = (np.sign(fl.dropna()).diff() != 0).sum() / max(len(fl.dropna()) / 252, 1)
        rows.append({
            "Index": t, "What it is": ds.CBOE_SERIES[t][0],
            "Direction": f"{cboe.direction_label(dirs[t])} ({dirs[t]:+.2f})",
            "Latest close": round(float(closes[t].dropna().iloc[-1]), 2),
            flow_name: round(float(fl.dropna().iloc[-1]), 1),
            "Reading": "Risk-off" if risk_on.dropna().iloc[-1] < 0 else "Risk-on",
            f"Lead / lag vs {sig_asset}": verdict,
            "Corr. with next 20 days": round(corr[20], 2),
            f"{sig_asset} next 20d when risk-off":
                f"{both[both.f == 1].r.mean():+.1%}" if (both.f == 1).any() else "",
            f"{sig_asset} next 20d when risk-on":
                f"{both[both.f == 0].r.mean():+.1%}" if (both.f == 0).any() else "",
            "Sign flips per year": round(float(flips), 0),
            **{f"Avg level in {regimes[q - 1]}": round(float(by_q.get(q, np.nan)), 1)
               for q in range(1, 5)},
        })
    st.write(f"**Scorecard** ({flow_name}; direction = correlation of daily changes with "
             f"{sig_asset})")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Reading: risk-on when the flow points the market's way (above 0 for indexes that "
               "move with it, below 0 for ones that move against it). Lead / lag and the "
               "next-20-day numbers are tested the same way as the signals above.")

    with st.expander("How the correlation composite is built"):
        st.markdown(
            "Dr. N's idea: one score from all of Cboe's implied-correlation indexes "
            f"({', '.join(ds.COR_SERIES)}). Each one's RSI 10'd and Z-score 10'd are averaged "
            "together, and the result is capped at −10 and +10. Above 0 means traders expect "
            "stocks to move together more than usual, which happens in selloffs. The 10-, 30-, "
            "70- and 90-day series start in 2006 like COR1M.")
        if len(comp):
            st.metric("Composite today", f"{comp.dropna().iloc[-1]:+.1f}")

    export = pd.DataFrame({f"{t} close": closes[t] for t in avail})
    for t in avail:
        export[f"{t} RSI 10'd"] = cboe.rsi_10d(closes[t])
        export[f"{t} Z-Score 10'd"] = cboe.z_10d(closes[t])
    export["Correlation composite"] = comp
    st.download_button("Download Cboe signals CSV", export.round(4).to_csv(index_label="Date"),
                       "cboe_signals.csv", "text/csv")
    st.caption("Data: Cboe Global Indices daily history files (cboe.com).")
