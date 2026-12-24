"""
Saved prices, so the website doesn't have to download years of Yahoo data when it opens.

Every evening the daily job (build_cache.py) downloads adjusted closes since 2005 for every
ticker the site uses by default and uploads them as one file to the repo's "data-cache"
release. The website downloads that one file instead of making many Yahoo calls. If the file
is missing, out of date or doesn't have a ticker, the site falls back to Yahoo as before.
The file lives in a release, not in the repo, so the repo doesn't grow every day.
"""
import io

import pandas as pd
from pandas.tseries.offsets import CustomBusinessDay

import lab
import regime_model as rm

URL = ("https://github.com/joseguardianez/regime-model/releases/download/"
       "data-cache/prices.csv.gz")
START = "2005-01-01"
SIGNAL_TICKERS = ["^VIX", "^VIX3M", "WOOD", "GLD", "HYG", "IEF", "CPER", "IWM", "SPY", "RSP",
                  "^TNX", "^IRX"]
VOL_TICKERS = ["^VIX", "^VIX3M", "^IRX", "^VIX9D", "^VVIX", "^SKEW"]
CACHE_TICKERS = sorted(
    {t for names in rm.BUCKETS.values() for t in names}
    | {t for names in lab.ETF_BUCKETS.values() for t in names}
    | set(lab.BENCHMARKS) | {"QQQ", "AMD"} | set(SIGNAL_TICKERS) | set(VOL_TICKERS))


def expected_last_day(now=None):
    """The last trading day whose close the evening job should have saved by now (New York
    time): today after 8 pm on a trading day, otherwise the trading day before."""
    now = now or pd.Timestamp.now(tz="America/New_York")
    today = now.tz_localize(None).normalize()
    days = pd.date_range(today - pd.Timedelta(days=12), today,
                         freq=CustomBusinessDay(calendar=lab.NYSEHolidays()))
    if len(days) and days[-1] == today and now.hour < 20:
        days = days[:-1]
    return days[-1] if len(days) else today


def read(content):
    return pd.read_csv(io.BytesIO(content), compression="gzip", index_col=0, parse_dates=True)


def fetch():
    """The saved prices, or None if they can't be downloaded or are out of date."""
    import requests
    try:
        r = requests.get(URL, timeout=15)
        if r.status_code != 200:
            return None
        df = read(r.content)
    except Exception:
        return None
    if df.empty or df.index.max() < expected_last_day():
        return None
    return df


def split(df, tickers, start):
    """(prices for the tickers the cache has, from `start`; tickers it doesn't have)."""
    if df is None:
        return None, list(tickers)
    have = [t for t in tickers if t in df.columns and df[t].notna().any()]
    missing = [t for t in tickers if t not in have]
    part = df.loc[pd.Timestamp(start):, have] if have else None
    return part, missing
