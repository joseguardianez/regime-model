"""
How sure can we be? Statistical checks on the backtest results and the live calls.
==============================================================================

A backtest gives one number per strategy (a Sharpe ratio, a worst drop) from one history.
These functions ask how much those numbers could move if history had gone a little
differently, so a difference between two strategies can be told apart from luck.

- compare(): a paired block bootstrap. It rebuilds thousands of alternative histories by
  stitching together random one-month blocks of the real days (whole months keep calm and
  stormy stretches together), runs both strategies on the same alternative days, and
  reports 95% ranges for their Sharpe ratios and worst drops and for the gap between them.
- drawdowns(): the biggest drops, with when they started, bottomed and recovered.
- luck_bar(): when several setups are tried and the best one is kept, the best looks good
  partly by luck. This is how far ahead of the plain version the best of N setups would
  be expected to finish from luck alone.
- binomial_tail() and calls_needed(): for the live record. Picking one of four groups at
  random is right 1 time in 4, so how many right calls out of N would rule out luck?

The nightly machine-learning job (ml_lab.py) runs these on its daily returns and saves the
answers in ml_all.json, which the Start here tab shows. No Streamlit in here, so the tests
can check the math directly.
"""
import math

import numpy as np
import pandas as pd

DAYS_PER_YEAR = 252


def _sharpe(r, c):
    """Same formula as lab.stats: mean return over cash, over the spread of returns, a year."""
    sd = r.std(axis=-1, ddof=1)
    return np.where(sd > 0, (r - c).mean(axis=-1) / np.where(sd > 0, sd, 1)
                    * np.sqrt(DAYS_PER_YEAR), np.nan)


def _worst_drop(r):
    growth = np.cumprod(1 + r, axis=-1)
    return (growth / np.maximum.accumulate(growth, axis=-1) - 1).min(axis=-1)


def _per_year(r):
    return np.prod(1 + r, axis=-1) ** (DAYS_PER_YEAR / r.shape[-1]) - 1


def block_bootstrap(n, n_boot=2000, block=21, seed=0):
    """Row i holds the day numbers of alternative history i: random blocks of `block` days
    in a row (wrapping round at the end), stitched together to the same length n."""
    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(n / block)
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)) % n
    return idx.reshape(n_boot, -1)[:, :n]


def _range(x):
    return float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))


def compare(a, b, cash=None, n_boot=2000, block=21, seed=0):
    """Strategy a against strategy b, both daily returns. Only days both have are used.
    Returns each one's Sharpe, worst drop and return per year with 95% ranges, the Sharpe
    gap (a minus b) with its range, and the share of alternative histories in which a had
    the higher Sharpe and the smaller worst drop."""
    df = pd.concat({"a": a, "b": b}, axis=1).dropna()
    c = (cash.reindex(df.index).fillna(0) if cash is not None
         else pd.Series(0.0, index=df.index)).to_numpy()
    ra, rb = df["a"].to_numpy(), df["b"].to_numpy()
    idx = block_bootstrap(len(df), n_boot, block, seed)
    ba, bb, bc = ra[idx], rb[idx], c[idx]
    sa, sb = _sharpe(ba, bc), _sharpe(bb, bc)
    da, db = _worst_drop(ba), _worst_drop(bb)
    out = {"days": len(df), "first": f"{df.index[0]:%Y-%m-%d}", "last": f"{df.index[-1]:%Y-%m-%d}",
           "n_boot": n_boot, "block": block}
    for k, r, s, d in (("a", ra, sa, da), ("b", rb, sb, db)):
        out[k] = {"sharpe": float(_sharpe(r, c)), "sharpe_range": _range(s),
                  "worst_drop": float(_worst_drop(r)), "worst_drop_range": _range(d),
                  "per_year": float(_per_year(r))}
    gap = sa - sb
    out["sharpe_gap"] = out["a"]["sharpe"] - out["b"]["sharpe"]
    out["sharpe_gap_range"] = _range(gap)
    out["sharpe_gap_sd"] = float(np.nanstd(gap, ddof=1))
    out["share_higher_sharpe"] = float(np.mean(gap > 0))
    out["share_smaller_drop"] = float(np.mean(da > db))
    return out


def drawdowns(ret, top=3, min_depth=0.05):
    """The biggest drops in value: where it peaked, bottomed and got back to the peak
    (None if it hasn't yet), deepest first."""
    ret = ret.dropna()
    growth = (1 + ret).cumprod()
    peak = growth.cummax()
    dd = growth / peak - 1
    episodes, start = [], None
    for day, v in dd.items():
        if v < 0 and start is None:
            start = day
        elif v == 0 and start is not None:
            episodes.append((start, day))
            start = None
    if start is not None:
        episodes.append((start, None))
    out = []
    for s, e in episodes:
        part = dd.loc[s:e] if e is not None else dd.loc[s:]
        trough = part.idxmin()
        if -part.min() >= min_depth:
            peak_day = growth.loc[:s].index[-2] if growth.index.get_loc(s) > 0 else s
            out.append({"peak": f"{peak_day:%Y-%m-%d}", "bottom": f"{trough:%Y-%m-%d}",
                        "recovered": None if e is None else f"{e:%Y-%m-%d}",
                        "depth": float(part.min())})
    return sorted(out, key=lambda x: x["depth"])[:top]


def expected_max_normal(n):
    """Average of the largest of n independent standard normal draws (0 for n = 1)."""
    if n <= 1:
        return 0.0
    x = np.linspace(-8, 8, 16001)
    pdf = np.exp(-x ** 2 / 2) / math.sqrt(2 * math.pi)
    cdf = 0.5 * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))
    dens = n * pdf * cdf ** (n - 1)
    return float(np.sum(x * dens) * (x[1] - x[0]))


def luck_bar(n_tried, gap_sd):
    """How far the best of n_tried setups would be expected to beat the plain one on Sharpe
    from luck alone, if none were really better: the spread of one Sharpe gap (gap_sd, from
    compare) times the expected best of n_tried normal draws. The setups overlap a lot, so
    this treats them as more independent than they are: the real bar is somewhat lower."""
    return gap_sd * expected_max_normal(n_tried)


def binomial_tail(hits, n, p=0.25):
    """Chance of at least `hits` right out of n by luck, if each is right with chance p."""
    return sum(math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(hits, n + 1))


def calls_needed(n, p=0.25, alpha=0.05):
    """The fewest right calls out of n that luck would reach less than alpha of the time
    (None if even n out of n isn't enough)."""
    for k in range(n + 1):
        if binomial_tail(k, n, p) < alpha:
            return k
    return None
