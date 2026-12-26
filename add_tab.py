"""
The Add tickers tab: rank any tickers by the quad they've done best in (getETF
method) and add them to the buckets.
"""
import pandas as pd
import streamlit as st

from app_data import rank_tickers
from app_settings import REGIMES
from app_ui import add_to_buckets, parse_tickers, yahoo_column, yahoo_url


def render(ctx):
    """Draw the tab. `ctx` holds the page's data and settings (see streamlit_app.py)."""
    user_buckets = ctx.user_buckets
    st.markdown(
        "Type ticker symbols and the site ranks each one with the **getETF method** from "
        "ETF_Bucketing.xlsm: its average daily return in each macro quad since 2005 (or since it "
        "started trading). The stock belongs in the bucket where it ranks first.")
    add_text = st.text_area("Tickers (separate with commas or spaces, up to 100)",
                            key="add_text", placeholder="e.g. NVDA, KO, NEM, ULTA")
    if st.button("Rank tickers", type="primary"):
        wanted = parse_tickers(add_text)[:100]
        if wanted:
            st.session_state["ranked"] = rank_tickers(tuple(wanted))
        else:
            st.warning("Type at least one ticker first.")
    ranked = st.session_state.get("ranked")
    if ranked is not None and len(ranked):
        st.dataframe(ranked.assign(Ticker=ranked["Ticker"].map(yahoo_url)), hide_index=True,
                     width="stretch", column_config={"Ticker": yahoo_column("Ticker")})
        valid = ranked.dropna(subset=["Best quad"]).set_index("Ticker")
        if len(valid):
            pick_add = st.multiselect("Add these to their best bucket", list(valid.index),
                                      default=list(valid.index), key="pick_add")
            st.button(f"Add {len(pick_add)} ticker(s) to the model", type="primary",
                      on_click=add_to_buckets, args=({t: valid.loc[t, "Bucket"] for t in pick_add},),
                      disabled=not pick_add)

    st.divider()
    st.subheader("Current buckets")
    longest = max(len(v) for v in user_buckets.values())
    st.dataframe(pd.DataFrame({r: [yahoo_url(t) for t in user_buckets[r]]
                               + [None] * (longest - len(user_buckets[r])) for r in REGIMES}),
                 hide_index=True, width="stretch",
                 column_config={r: yahoo_column(r) for r in REGIMES})
    st.caption("Click a ticker to open its Yahoo Finance page. "
               "Your changes are saved in this page's link, so they stay when you reload. "
               "Bookmark or share the link to keep them. To remove a ticker, delete it from its "
               "box in the sidebar. **Reset buckets to defaults** in the sidebar undoes everything.")
