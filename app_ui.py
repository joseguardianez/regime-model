"""Small pieces of the page: number formatting, Yahoo Finance links, reading typed tickers,
the buttons that change the buckets, and tables that keep their first column in view."""
import pandas as pd
import streamlit as st

from app_data import load_asset
from app_settings import DEFAULT_START, REGIMES


def pct_cols(df, cols, plus=True):
    """Format chosen columns as percents for display."""
    out = df.copy()
    for c in cols:
        out[c] = out[c].map(lambda x: "" if pd.isna(x) else (f"{x:+.1%}" if plus else f"{x:.0%}"))
    return out


def num_cols(df, cols, digits=2):
    out = df.copy()
    for c in cols:
        out[c] = out[c].map(lambda x: "" if pd.isna(x) else f"{x:.{digits}f}")
    return out


# ----------------------------------------------------------------------------------
# Adding tickers: getETF-style ranking, saved buckets
# ----------------------------------------------------------------------------------
def yahoo_url(ticker):
    """Yahoo Finance page for a ticker (Yahoo writes BRK.B as BRK-B)."""
    return "https://finance.yahoo.com/quote/" + ticker.replace(".", "-") if ticker else None


def yahoo_column(label):
    """Table column that shows the ticker and opens its Yahoo Finance page when clicked."""
    return st.column_config.LinkColumn(label, display_text=r"https://finance\.yahoo\.com/quote/(.+)",
                                       help="Click a ticker to open it on Yahoo Finance")


def parse_tickers(text):
    """'tsla, panw  meta' -> ['TSLA', 'PANW', 'META'] (commas or spaces, no repeats)."""
    out = []
    for t in text.replace(",", " ").split():
        t = t.strip().upper()
        if t and t not in out:
            out.append(t)
    return out


def add_to_buckets(assignments):
    """Button callback: put each ticker in its bucket (and take it out of any other)."""
    for ticker, regime in assignments.items():
        for r in REGIMES:
            key = f"bucket_{r}"
            names = [t for t in parse_tickers(st.session_state[key]) if t != ticker]
            if r == regime:
                names.append(ticker)
            st.session_state[key] = ", ".join(names)


def add_compare(key):
    """Callback for the Compare against boxes: clean up a typed ticker and, if Yahoo has
    data for it, save it to Outside assets so it stays in the list (and in the page link)."""
    t = (st.session_state.get(key) or "").strip().upper()
    if not t:
        return
    start = str(st.session_state.get("start", DEFAULT_START))
    saved = parse_tickers(st.session_state["outside_text"])
    if load_asset(t, start).empty:
        st.session_state["compare_error"] = t
        st.session_state[key] = saved[0] if saved else None
        return
    st.session_state[key] = t
    if t not in saved:
        st.session_state["outside_text"] = ", ".join(saved + [t])


BUCKET_PARAMS = ["q1", "q2", "q3", "q4", "out"]


def drop_bucket_params():
    """Remove only this app's bucket settings from the link (the tab setting is managed by
    the tabs themselves and can't be touched here)."""
    for k in BUCKET_PARAMS:
        if k in st.query_params:
            del st.query_params[k]


def reset_buckets():
    """Button callback: forget edits and go back to the default buckets."""
    for r in REGIMES:
        st.session_state.pop(f"bucket_{r}", None)
    st.session_state.pop("outside_text", None)
    st.session_state.pop("buckets_ready", None)
    drop_bucket_params()


def dataframe_pinned(data=None, *args, **kwargs):
    frame = data.data if type(data).__name__ == "Styler" else data
    if kwargs.get("hide_index") and isinstance(frame, pd.DataFrame) and len(frame.columns) > 2:
        first = frame.columns[0]
        cfg = dict(kwargs.get("column_config") or {})
        old = cfg.get(first)
        if old is None:
            cfg[first] = st.column_config.Column(pinned=True)
        elif isinstance(old, dict) and old.get("pinned") is None:
            cfg[first] = {**old, "pinned": True}
        kwargs["column_config"] = cfg
    return st._plain_dataframe(data, *args, **kwargs)
