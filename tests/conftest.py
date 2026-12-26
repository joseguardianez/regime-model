"""
Shared setup for the tests. They run with no internet: Yahoo Finance returns made-up prices
(the same ones every run), every other web request fails, and the saved-price file is
treated as missing. So the tests check that the code works, not what the market did.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

DAYS = pd.bdate_range("2005-01-03", "2026-12-24")


def fake_series(ticker):
    """Made-up daily prices for a ticker, the same every run."""
    rng = np.random.default_rng(sum(ord(c) * (i + 1) for i, c in enumerate(ticker)))
    if ticker.startswith("^VIX") or ticker in ("^VVIX", "^SKEW"):
        base = {"^VIX": 18, "^VIX3M": 20, "^VIX9D": 17, "^VVIX": 90, "^SKEW": 135}.get(ticker, 20)
        x = np.zeros(len(DAYS))
        for i in range(1, len(DAYS)):
            x[i] = 0.97 * x[i - 1] + rng.normal(0, 0.06)
        return pd.Series(base * np.exp(x), index=DAYS)
    if ticker in ("^IRX", "^TNX"):
        return pd.Series(np.clip(2 + np.cumsum(rng.normal(0, 0.03, len(DAYS))), 0.01, 6),
                         index=DAYS)
    return pd.Series(50 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, len(DAYS)))), index=DAYS)


def fake_download(tickers, start=None, **kwargs):
    """Stands in for yfinance.download: same column layout, made-up prices."""
    tickers = [tickers] if isinstance(tickers, str) else list(tickers)
    cols = {}
    for t in tickers:
        s = fake_series(t)
        if start:
            s = s.loc[pd.Timestamp(start):]
        for field in ("Adj Close", "Close", "High", "Low", "Open", "Volume"):
            cols[(field, t)] = s if field != "Volume" else s * 0 + 1e6
    df = pd.DataFrame(cols)
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df


class NoTicker:
    """Stands in for yfinance.Ticker: option chains and quotes aren't available offline."""
    def __init__(self, *args, **kwargs):
        raise ConnectionError("offline test")


@pytest.fixture
def offline(monkeypatch):
    import requests
    import yfinance as yf

    import price_cache

    def no_net(*args, **kwargs):
        raise requests.exceptions.ConnectionError("offline test")

    monkeypatch.setattr(yf, "download", fake_download)
    monkeypatch.setattr(yf, "Ticker", NoTicker)
    monkeypatch.setattr(requests, "get", no_net)
    monkeypatch.setattr(requests.Session, "get", lambda self, *a, **k: no_net())
    monkeypatch.setattr(price_cache, "fetch", lambda: None)
