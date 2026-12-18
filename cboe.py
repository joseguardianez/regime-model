"""
Cboe options signals, worked out the way the class Tactical tab does it (Dr. N's sheet).

For a daily close B:
    RSI side   C = change, D = gain, E = loss, F/G = 21-day averages, H = F/G (if G is 0, keep
               yesterday's H), I = 100 - 100/(1+H), J = (I - 50) / 5            -> "RSI 10'd"
    Z side     L/M = 21-day average and standard deviation, N = (B - L) / M,
               O = 5-day average of N, P = O / (1/3)                            -> "Z-Score 10'd"
Both land on roughly a -10 to +10 scale.

Some of these indexes rise with stocks (PutWrite, BuyWrite) and some rise when stocks fall
(implied correlation, left-tail volatility). The direction isn't assumed: it's measured from
the daily changes against the market, and the "risk-on" reading flips the sign of the ones
that move against it.
"""
import numpy as np
import pandas as pd

import data_sources as ds

WINDOW = 21
Z_SMOOTH = 5
FLOWS = {"Z-Score (5DMA) 10'd": "z", "RSI 10'd": "rsi"}
WARN_TICKER = "COR1M"


def rsi_10d(close, n=WINDOW):
    close = close.dropna()
    chg = close.diff()
    up, down = chg.clip(lower=0), (-chg).clip(lower=0)
    avg_up, avg_down = up.rolling(n).mean(), down.rolling(n).mean()
    rs = (avg_up / avg_down).where(avg_down > 0)
    rs = rs.where(avg_up.notna()).ffill().where(avg_up.notna())   # =IF(G=0, H_prev, F/G)
    return ((100 - 100 / (1 + rs)) - 50) / 5


def z_10d(close, n=WINDOW, smooth=Z_SMOOTH):
    close = close.dropna()
    z = (close - close.rolling(n).mean()) / close.rolling(n).std()    # STDEV = sample
    return z.rolling(smooth).mean() * 3


def flow(close, kind):
    return z_10d(close) if kind == "z" else rsi_10d(close)


def direction(close, market):
    """Correlation of daily % changes with the market. Positive = moves with it."""
    both = pd.DataFrame({"x": close, "m": market}).dropna().pct_change().dropna()
    return float(both["x"].corr(both["m"])) if len(both) > 60 else np.nan


def direction_label(corr):
    if pd.isna(corr):
        return "not enough data"
    return "moves with the market" if corr > 0 else "moves against it"


def composite(closes, tickers=ds.COR_SERIES):
    """Implied-correlation composite: each series' RSI 10'd and Z-score 10'd averaged into one
    number, capped at -10 and +10. Above 0 = stocks expected to move together more (stress)."""
    parts = []
    for tk in tickers:
        if tk in closes and closes[tk].notna().sum() > 60:
            c = closes[tk].dropna()
            parts += [rsi_10d(c), z_10d(c)]
    if not parts:
        return pd.Series(dtype=float)
    return pd.concat(parts, axis=1).mean(axis=1, skipna=True).clip(-10, 10).rename("Composite")


def early_warning(cor_z, winner_num, threshold=0.0):
    """1 on days the COR1M z-score is above the threshold while the stock vote says quad 1 or 2."""
    both = pd.DataFrame({"z": cor_z, "q": winner_num}).dropna()
    on = (both["z"] > threshold) & both["q"].isin([1, 2])
    return on.astype(int)


def warning_track_record(warn, winner_num, asset, days=20, within=30):
    """What happened after the warning switched on: the asset's next `days` return and whether
    the stock vote reached quad 3 or 4 within `within` trading days."""
    warn = warn.reindex(asset.index).fillna(0)
    starts = warn.index[(warn == 1) & (warn.shift(1) == 0)]
    fwd = asset.shift(-days) / asset - 1
    q = winner_num.reindex(asset.index)
    rows = []
    for d in starts:
        i = asset.index.get_loc(d)
        ahead = q.iloc[i + 1:i + 1 + within]
        rows.append({"Date": d, f"Next {days} days": fwd.loc[d],
                     "Quad 3/4 followed": bool(ahead.isin([3, 4]).any()) if len(ahead) else np.nan})
    events = pd.DataFrame(rows)
    base_q34 = np.nan
    if len(q.dropna()):
        hits = [q.iloc[i + 1:i + 1 + within].isin([3, 4]).any()
                for i in range(0, len(q) - within, 5) if q.iloc[i] in (1, 2)]
        base_q34 = float(np.mean(hits)) if hits else np.nan
    return events, base_q34
