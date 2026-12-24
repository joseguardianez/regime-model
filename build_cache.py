"""
Save adjusted closes since 2005 for every ticker the website uses by default, as one
compressed file (see price_cache.py). Run by the daily job, which uploads the file to the
repo's "data-cache" release.

    python build_cache.py [output path]
"""
import sys

import pandas as pd
import yfinance as yf

import lab
import price_cache


def main(out="prices.csv.gz"):
    tickers = price_cache.CACHE_TICKERS
    frames = []
    for i in range(0, len(tickers), 30):
        chunk = tickers[i:i + 30]
        data = yf.download(chunk, start=price_cache.START, auto_adjust=False, progress=False)
        adj = data["Adj Close"] if "Adj Close" in data.columns.get_level_values(0) else data["Close"]
        frames.append(lab.fill_missing(adj, chunk, price_cache.START))
    px = pd.concat(frames, axis=1)
    px = px.loc[:, ~px.columns.duplicated()].dropna(how="all").sort_index()
    empty = [t for t in tickers if t not in px or px[t].isna().all()]
    px.to_csv(out, float_format="%.10g", compression="gzip")
    print(f"Saved {px.shape[1]} tickers x {len(px)} days through {px.index[-1]:%Y-%m-%d} "
          f"to {out}" + (f"; no data for {', '.join(empty)}" if empty else ""), flush=True)
    if px.index[-1] < price_cache.expected_last_day() - pd.Timedelta(days=4):
        sys.exit("The newest prices are more than a few days old, so the file wasn't saved.")


if __name__ == "__main__":
    main(*sys.argv[1:])
