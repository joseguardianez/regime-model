"""The website's copy of the saved prices (price_cache.py), downloaded once per half hour."""
import streamlit as st

import price_cache


@st.cache_data(ttl=30 * 60, show_spinner="Loading saved prices...")
def saved_prices():
    return price_cache.fetch()


def split(tickers, start):
    """(saved prices for the tickers the file has, from `start`; tickers it doesn't have)."""
    return price_cache.split(saved_prices(), list(tickers), start)
