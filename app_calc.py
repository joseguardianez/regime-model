"""The math behind the website, with no Streamlit in it: the stock votes and regimes
(same steps as the stock sheets and the VOTE sheet), the warning signals and their
lead/lag tests, and the backtest helpers. The tests in tests/ check these directly."""
import numpy as np
import pandas as pd

import lab
from app_settings import HV_DAYS, MACD_LONG, MACD_SHORT, REGIMES, RSI_LONG, RSI_SHORT, VRP_AVG_DAYS


# ----------------------------------------------------------------------------------
# Model (same steps as the stock sheets and the VOTE sheet)
# ----------------------------------------------------------------------------------
def rsi(close, days):
    change = close.diff()                             # T / AB
    gain = change.clip(lower=0)                       # U / AC
    loss = (-change).clip(lower=0)                    # V / AD
    rs = gain.rolling(days).mean() / loss.rolling(days).mean()   # W/X, AE/AF
    return 100 - 100 / (1 + rs)                       # Z / AH


def macd_rule(close, fast, slow, signal):
    line = close.rolling(fast).mean() - close.rolling(slow).mean()   # K / P
    return (line.rolling(signal).mean().round(10) > 0).astype(int)   # M / R


def stock_vote(close, vix):
    """1 = BUY, 0 = SELL for one stock, every day (AL column)."""
    hv5 = close.pct_change().rolling(HV_DAYS).std() * np.sqrt(252) * 100       # D
    vrp_5dma = (vix - hv5).rolling(VRP_AVG_DAYS).mean()                         # F, G
    calm = vrp_5dma.round(10) > 0                                               # H
    macd = np.where(calm, macd_rule(close, *MACD_LONG), macd_rule(close, *MACD_SHORT))    # S
    rsi_ok = np.where(calm, rsi(close, RSI_LONG).round(10) > 50,
                      rsi(close, RSI_SHORT).round(10) > 50)                     # AJ
    vote = pd.Series(((macd == 1) & rsi_ok).astype(float), index=close.index)
    first = close.first_valid_index()
    if first is None:
        return vote * np.nan
    warmup = close.index.get_loc(first) + max(MACD_LONG[1] + MACD_LONG[2], RSI_LONG + 1)
    vote.iloc[:warmup] = np.nan                        # not enough history yet
    return vote


def build_regimes(prices, vix, buckets, smooth_days):
    votes = pd.DataFrame({t: stock_vote(prices[t], vix) for t in prices})
    raw = pd.DataFrame({r: votes[buckets[r]].mean(axis=1) for r in REGIMES})   # G, N, U, AB
    score = raw.rolling(smooth_days).mean()                                     # H, O, V, AC
    ready = score.dropna().round(10)
    winner = ready.idxmax(axis=1)                      # ties go to the first regime, like AJ
    winner_num = winner.map({r: i + 1 for i, r in enumerate(REGIMES)}).reindex(score.index)
    return votes, raw, score, winner_num


def lag_test(score, asset_price, window=20, max_lag=15):
    """Correlation of a regime score with the asset's 20-day return ending `lag` days ago."""
    past_return = asset_price / asset_price.shift(window) - 1
    return pd.Series({lag: score.corr(past_return.shift(lag)) for lag in range(max_lag + 1)})


# ----------------------------------------------------------------------------------
# Warning signals
# ----------------------------------------------------------------------------------
yield_pct = lab.yield_pct


def compute_signal(spec, px, lookback):
    """Returns a table with the signal's level, a risk-on measure (higher = calmer) and a
    0/1 warning flag (1 = risk-off)."""
    a, b = spec["tickers"]
    if a not in px or b not in px or px[a].isna().all() or px[b].isna().all():
        return None
    out = pd.DataFrame(index=px.index)
    if spec["kind"] == "ratio":
        level = px[a] / px[b]
        change = level / level.shift(lookback) - 1
        out["level"], out["risk_on"] = level, change
        out["warning"] = (change < 0).astype(float).where(change.notna())
    elif spec["kind"] == "vixterm":
        level = px[a] / px[b]
        smooth = level.rolling(5).mean()
        out["level"], out["risk_on"] = level, 1 - smooth
        out["warning"] = (smooth > 1).astype(float).where(smooth.notna())
    else:  # yield curve
        level = yield_pct(px[a]) - yield_pct(px[b])
        out["level"], out["risk_on"] = level, level
        out["warning"] = (level < 0).astype(float).where(level.notna())
    return out


def lead_lag(risk_on, asset, window=20, max_shift=30):
    """Correlation of a risk-on measure with the asset's 20-day return, for windows ending
    k trading days from today. Positive k = a future window (the signal leads)."""
    return pd.Series({k: risk_on.corr(asset.shift(-k) / asset.shift(-k + window) - 1)
                      for k in range(-max_shift, max_shift + 1)})


def lag_verdict(corr):
    best = int(corr.idxmax())
    if corr.max() < 0.1:
        return best, "No clear link"
    if best > 2:
        return best, f"Leads by ~{best} days"
    if best < -2:
        return best, f"Lags by ~{-best} days"
    return best, "Moves at the same time"


def forward_returns(flag, asset, days=20):
    """Average asset return over the next `days` trading days, split by the flag."""
    fwd = asset.shift(-days) / asset - 1
    df = pd.DataFrame({"flag": flag, "fwd": fwd}).dropna()
    on, off = df[df.flag == 1].fwd, df[df.flag == 0].fwd
    return (on.mean() if len(on) else np.nan, off.mean() if len(off) else np.nan,
            len(on) / len(df) if len(df) else np.nan)


# ----------------------------------------------------------------------------------
# Backtesting
# ----------------------------------------------------------------------------------
def winner_from(raw, smooth):
    """Regime Winner and loser (1-4) for a given smoothing, with the sheet's tie rule."""
    sc = raw.rolling(smooth).mean()
    ready = sc.dropna().round(10)
    num = {r: i + 1 for i, r in enumerate(REGIMES)}
    win = ready.idxmax(axis=1).map(num).reindex(sc.index)
    lose = ready.idxmin(axis=1).map(num).reindex(sc.index)
    return win, lose


def hold(pos, asset_ret, cash_ret, delay, cost):
    """Daily returns of keeping `pos` (0 to 1) in the asset and the rest in cash. The position
    is decided at a close and traded `delay` days later; `cost` is charged per 100% traded."""
    held = pos.shift(delay)
    return held * asset_ret + (1 - held) * cash_ret - held.diff().abs().fillna(0) * cost


def rotate(choice, bucket_ret, cash_ret, delay, cost):
    """Hold the bucket picked each day (1-4) at equal weight. Switching buckets means selling
    everything and buying the new bucket, so it costs 2x."""
    held = choice.shift(delay)
    vals, idx = bucket_ret.to_numpy(), held.to_numpy()
    out = np.full(len(held), np.nan)
    ok = ~np.isnan(idx)
    out[ok] = vals[np.flatnonzero(ok), idx[ok].astype(int) - 1]
    ret = pd.Series(out, index=held.index).fillna(cash_ret)
    switched = (held != held.shift()) & held.notna() & held.shift().notna()
    return ret - switched.astype(float) * 2 * cost


def perf(ret, cash_ret, pos=None):
    """Summary stats for a daily return series."""
    ret = ret.dropna()
    if len(ret) < 60:
        return {}
    years = len(ret) / 252
    growth = (1 + ret).cumprod()
    excess = ret - cash_ret.reindex(ret.index).fillna(0)
    sd = ret.std()
    out = {"Total return": growth.iloc[-1] - 1,
           "Per year (CAGR)": growth.iloc[-1] ** (1 / years) - 1,
           "Volatility": sd * np.sqrt(252),
           "Sharpe": excess.mean() / sd * np.sqrt(252) if sd > 0 else np.nan,
           "Worst drop": (growth / growth.cummax() - 1).min()}
    if pos is not None:
        p = pos.reindex(ret.index)
        out["Time invested"] = p.mean()
        out["Trades per year"] = (p.diff().abs() > 0).sum() / years
    return out


def sharpe_of(ret, cash_ret):
    sd = ret.std()
    return (ret - cash_ret).mean() / sd * np.sqrt(252) if sd > 0 else np.nan


def fmt_perf(rows):
    """Format a {name: perf dict} table for display."""
    df = pd.DataFrame(rows).T
    for col in df.columns:
        if col in ("Sharpe", "Trades per year"):
            df[col] = df[col].map(lambda x: "" if pd.isna(x) else f"{x:.2f}" if col == "Sharpe"
                                  else f"{x:.1f}")
        else:
            df[col] = df[col].map(lambda x: "" if pd.isna(x) else f"{x:+.1%}"
                                  if col in ("Total return", "Per year (CAGR)", "Worst drop")
                                  else f"{x:.0%}")
    return df.rename_axis("Strategy").reset_index()


def _shift_matrix(vals, n, seed):
    """The real series (row 0) plus n copies circularly shifted by random amounts (same shifts
    as the original luck test, so results match it exactly)."""
    rng = np.random.default_rng(seed)
    T = len(vals)
    ks = rng.integers(126, max(127, T - 126), n)
    idx = (np.arange(T)[None, :] - ks[:, None]) % T
    return np.vstack([vals[None, :], vals[idx]])


def _sharpe_rows(R, c):
    """Sharpe of each row the same way sharpe_of does it (NaNs skipped)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        ex = np.nanmean(R - c[None, :], axis=1)
        sd = np.nanstd(R, axis=1, ddof=1)
        return np.where(sd > 0, ex / sd * np.sqrt(252), np.nan)


def luck_hold(held, asset_ret, cash_ret, cost, n=1000, seed=0):
    """Luck test for 'invested or in cash' strategies, all 1,000 shifts at once."""
    H = _shift_matrix(held.to_numpy(dtype=float), n, seed)
    a, c = asset_ret.to_numpy(dtype=float), cash_ret.to_numpy(dtype=float)
    trades = np.abs(np.diff(H, axis=1, prepend=H[:, :1]))
    R = H * a[None, :] + (1 - H) * c[None, :] - trades * cost
    s = _sharpe_rows(R, c)
    return s[0], s[1:], float(np.mean(s[1:] >= s[0]))


def luck_rotate(choice, bucket_ret, cash_ret, cost, n=1000, seed=0):
    """Luck test for holding the winning bucket, all 1,000 shifts at once."""
    H = _shift_matrix(choice.to_numpy(dtype=float), n, seed)
    br, c = np.asarray(bucket_ret, dtype=float), cash_ret.to_numpy(dtype=float)
    T = H.shape[1]
    Hi = np.nan_to_num(H, nan=1).astype(int) - 1
    R = br[np.arange(T)[None, :], Hi]
    R = np.where(np.isnan(R) | np.isnan(H), c[None, :], R)
    sw = np.zeros_like(H)
    sw[:, 1:] = (H[:, 1:] != H[:, :-1])
    R = R - sw * 2 * cost
    s = _sharpe_rows(R, c)
    return s[0], s[1:], float(np.mean(s[1:] >= s[0]))


def luck_test(ret_fn, series, n=1000, seed=0):
    """Shift the strategy's timing by a random amount (keeps how often and how long it is in
    each state) and see how often random timing does as well. Returns the share of random
    versions with a Sharpe at least as high as the real one."""
    rng = np.random.default_rng(seed)
    real = ret_fn(series)
    vals = series.to_numpy()
    sims = []
    for k in rng.integers(126, max(127, len(vals) - 126), n):
        sims.append(ret_fn(pd.Series(np.roll(vals, k), index=series.index)))
    sims = np.array(sims)
    return real, sims, float((sims >= real).mean())


quad_for_dates = lab.quad_for_dates
