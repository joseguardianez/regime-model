"""
Options analytics from free Yahoo Finance option chains, for the Options tab and the daily job:

- dealer gamma exposure (GEX) by strike and expiration, the gamma flip, call and put walls
- a 3D gamma surface (total dealer gamma if price moved, over the next days)
- implied volatility: smile, term structure, 3D surface and put skew
- VIX options gamma
- volume-profile levels (value area high and low, point of control) from 5-minute bars
- a rules-based pre-market plan built from all of the above

GEX convention (the usual public one, as in SqueezeMetrics): dealers are assumed long the
calls and short the puts that customers hold, so

    GEX per strike = gamma x open interest x 100 x price^2 x 1%    (calls +, puts -)

in dollars of the underlying that dealers must buy or sell for a 1% move. Real dealer
positions aren't public; paid tools estimate them from trade data, so treat the sign as an
approximation. Yahoo data can be delayed and open interest updates once a day.
Pure numpy/pandas apart from the fetch functions (yfinance).
"""
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

MULT = 100
INDEX_ETF = {"^SPX": "SPY", "^GSPC": "SPY", "^NDX": "QQQ", "^RUT": "IWM"}
CHOICES = ["SPY", "QQQ", "^SPX", "^NDX", "IWM", "^VIX"]

try:                                    # exact normal CDF if scipy is around (Streamlit Cloud)
    from scipy.special import ndtr as _ndtr
except Exception:                       # numpy-only fallback (the GitHub job): error < 1e-7
    _ndtr = None


def norm_cdf(x):
    x = np.asarray(x, dtype=float)
    if _ndtr is not None:
        return _ndtr(x)
    z = np.abs(x) / math.sqrt(2)
    t = 1 / (1 + 0.3275911 * z)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 +
                                                                         t * 1.061405429))))
    erf = 1 - poly * np.exp(-z * z)
    return 0.5 * (1 + np.sign(x) * erf)


def norm_pdf(x):
    return np.exp(-0.5 * np.asarray(x, dtype=float) ** 2) / math.sqrt(2 * math.pi)


# ----------------------------------------------------------------------------------
# Black-76 (works for stocks, ETFs, indexes and VIX by pricing off the forward)
# ----------------------------------------------------------------------------------
def b76_d1(F, K, T, sig):
    return (np.log(F / K) + 0.5 * sig ** 2 * T) / (sig * np.sqrt(T))


def b76_price(F, K, T, sig, df, is_call):
    d1 = b76_d1(F, K, T, sig)
    d2 = d1 - sig * np.sqrt(T)
    call = df * (F * norm_cdf(d1) - K * norm_cdf(d2))
    put = df * (K * norm_cdf(-d2) - F * norm_cdf(-d1))
    return np.where(is_call, call, put)


def b76_gamma(F, K, T, sig, df):
    """Gamma per $1 move in the forward."""
    return df * norm_pdf(b76_d1(F, K, T, sig)) / (F * sig * np.sqrt(T))


def b76_delta(F, K, T, sig, df, is_call):
    d1 = b76_d1(F, K, T, sig)
    return np.where(is_call, df * norm_cdf(d1), -df * norm_cdf(-d1))


def implied_vol(price, F, K, T, df, is_call, lo=0.005, hi=5.0, iters=60):
    """Vectorized bisection. NaN where the price is outside what any volatility can give."""
    price, F, K, T, df = (np.asarray(a, dtype=float) for a in (price, F, K, T, df))
    is_call = np.asarray(is_call, dtype=bool)
    intrinsic = np.where(is_call, df * np.maximum(F - K, 0), df * np.maximum(K - F, 0))
    upper = np.where(is_call, df * F, df * K)
    ok = np.isfinite(price) & (price > intrinsic + 1e-9) & (price < upper) & (T > 0)
    a, b = np.full(price.shape, lo), np.full(price.shape, hi)
    for _ in range(iters):
        m = 0.5 * (a + b)
        too_high = b76_price(F, K, T, m, df, is_call) > price
        b = np.where(too_high, m, b)
        a = np.where(too_high, a, m)
    iv = 0.5 * (a + b)
    iv[~ok | (iv <= lo * 1.01) | (iv >= hi * 0.99)] = np.nan
    return iv


# ----------------------------------------------------------------------------------
# Fetching (yfinance)
# ----------------------------------------------------------------------------------
def _now_et():
    return pd.Timestamp.now(tz="America/New_York")


def fetch_chain(ticker, max_days=45, max_expirations=24, workers=4):
    """All calls and puts expiring within max_days, plus spot and the T-bill rate.
    Returns (chain DataFrame, info dict)."""
    import yfinance as yf
    tk = yf.Ticker(ticker)
    hist = tk.history(period="5d", interval="1d", auto_adjust=False)
    if hist.empty:
        raise RuntimeError(f"No price for {ticker}")
    spot = float(hist["Close"].dropna().iloc[-1])
    try:
        irx = yf.Ticker("^IRX").history(period="5d")["Close"].dropna()
        r = float(irx.iloc[-1]) / 100
        r = r / 10 if r > 0.2 else r
    except Exception:
        r = 0.04
    now = _now_et()
    today = now.normalize().tz_localize(None)
    exps = []
    for e in tk.options:
        d = pd.Timestamp(e)
        days = (d - today).days
        if days < 0 or days > max_days or (days == 0 and now.hour >= 16):
            continue
        exps.append(e)
    exps = exps[:max_expirations]
    if not exps:
        raise RuntimeError(f"No option expirations for {ticker} in the next {max_days} days")

    def one(e):
        for attempt in range(3):
            try:
                oc = tk.option_chain(e)
                parts = []
                for side, df in (("call", oc.calls), ("put", oc.puts)):
                    d = df[["strike", "bid", "ask", "lastPrice", "volume", "openInterest",
                            "impliedVolatility"]].copy()
                    d["type"], d["expiration"] = side, pd.Timestamp(e)
                    parts.append(d)
                return pd.concat(parts, ignore_index=True)
            except Exception:
                if attempt == 2:
                    return None
        return None

    with ThreadPoolExecutor(max_workers=workers) as ex:
        frames = [f for f in ex.map(one, exps) if f is not None and len(f)]
    if not frames:
        raise RuntimeError(f"Couldn't download the {ticker} option chain")
    chain = pd.concat(frames, ignore_index=True)
    info = {"ticker": ticker, "spot": spot, "rate": r, "asof": now.tz_localize(None),
            "price_date": hist.index[-1].tz_localize(None) if hist.index.tz else hist.index[-1]}
    return chain, info


def fetch_bars(ticker, days=10, interval="5m"):
    """Regular-hours intraday bars (Yahoo keeps 5-minute bars for about 60 days)."""
    import yfinance as yf
    df = yf.download(ticker, period=f"{days}d", interval=interval, auto_adjust=False,
                     progress=False, prepost=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    if df.index.tz is not None:
        df.index = df.index.tz_convert("America/New_York").tz_localize(None)
    return df


# ----------------------------------------------------------------------------------
# Cleaning: forwards, implied volatility and Greeks for every option
# ----------------------------------------------------------------------------------
def _mid(df):
    bid, ask = df["bid"].astype(float), df["ask"].astype(float)
    mid = (bid + ask) / 2
    good = (bid > 0) & (ask > 0) & (ask >= bid)
    return mid.where(good)


def prepare(chain, info, now=None):
    """Adds T, discount factor, forward (from put-call parity), a smoothed implied volatility,
    gamma, delta and GEX to every option."""
    now = info["asof"] if now is None else now
    c = chain.copy()
    for col in ("bid", "ask", "lastPrice", "volume", "openInterest", "impliedVolatility"):
        c[col] = pd.to_numeric(c[col], errors="coerce")
    c["volume"] = c["volume"].fillna(0)
    c["openInterest"] = c["openInterest"].fillna(0)
    close = c["expiration"] + pd.Timedelta(hours=16)
    c["T"] = ((close - now).dt.total_seconds() / (365 * 86400)).clip(lower=1 / (365 * 24 * 4))
    r = info["rate"]
    c["df"] = np.exp(-r * c["T"])
    c["mid"] = _mid(c)
    c["px"] = c["mid"].fillna(c["lastPrice"].where(c["lastPrice"] > 0))
    spot = info["spot"]
    fwd = {}
    for e, g in c.groupby("expiration"):
        calls = g[g["type"] == "call"].set_index("strike")
        puts = g[g["type"] == "put"].set_index("strike")
        both = calls.index.intersection(puts.index)
        est = None
        for col in ("mid", "px"):
            cp = (calls.loc[both, col] - puts.loc[both, col]).dropna()
            if len(cp) >= 2:
                near = cp.abs().sort_values().index[:5]
                d = float(g["df"].iloc[0])
                est = float(np.median([k + cp[k] / d for k in near]))
                break
        if est is None or not np.isfinite(est) or est <= 0 or abs(est / spot - 1) > 0.5 \
                and info["ticker"] != "^VIX":
            est = spot * math.exp(r * float(g["T"].iloc[0]))
        fwd[e] = est
    c["F"] = c["expiration"].map(fwd)
    is_call = (c["type"] == "call").to_numpy()
    iv_mid = implied_vol(c["mid"], c["F"], c["strike"], c["T"], c["df"], is_call)
    iv_last = implied_vol(c["px"], c["F"], c["strike"], c["T"], c["df"], is_call)
    yiv = c["impliedVolatility"].where(c["impliedVolatility"].between(0.02, 4))
    c["iv_raw"] = pd.Series(iv_mid, index=c.index).fillna(pd.Series(iv_last, index=c.index)) \
        .fillna(yiv)
    # One smile per expiration from out-of-the-money options (the liquid ones), used for both
    # the call and the put at each strike
    c["iv"] = np.nan
    for e, g in c.groupby("expiration"):
        F = g["F"].iloc[0]
        otm = g[((g["type"] == "put") & (g["strike"] < F)) |
                ((g["type"] == "call") & (g["strike"] >= F))]
        sm = otm.groupby("strike")["iv_raw"].mean().dropna()
        if len(sm) >= 3:                                # drop spikes vs neighbours
            med = sm.rolling(5, center=True, min_periods=1).median()
            sm = sm[(sm / med - 1).abs() < 0.5]
        if len(sm) == 0:
            sm = g.groupby("strike")["iv_raw"].mean().dropna()
        if len(sm) == 0:
            continue
        x = np.log(sm.index.to_numpy() / F)
        xs = np.log(g["strike"].to_numpy() / F)
        c.loc[g.index, "iv"] = np.interp(xs, x, sm.to_numpy())
    c["iv"] = c["iv"].clip(0.03, 4.0)
    c = c.dropna(subset=["iv", "F"])
    is_call = (c["type"] == "call").to_numpy()
    c["gamma"] = b76_gamma(c["F"], c["strike"], c["T"], c["iv"], c["df"])
    c["delta"] = b76_delta(c["F"], c["strike"], c["T"], c["iv"], c["df"], is_call)
    sign = np.where(is_call, 1.0, -1.0)
    c["gex"] = sign * c["gamma"] * c["openInterest"] * MULT * c["F"] ** 2 * 0.01
    c["days"] = (c["expiration"] - pd.Timestamp(now).normalize()).dt.days
    return c.reset_index(drop=True)


def oi_ok(c, min_share=0.2, min_total=1000):
    """Yahoo shows zero open interest outside market hours (before the open). Gamma levels are
    only meaningful when real open interest is there."""
    if c is None or len(c) == 0:
        return False
    oi = c["openInterest"]
    return bool((oi > 0).mean() >= min_share and oi.sum() >= min_total)


# ----------------------------------------------------------------------------------
# Gamma: by strike, totals, flip, walls, surface, heatmap
# ----------------------------------------------------------------------------------
def by_strike(c, lo=None, hi=None):
    """Call GEX, put GEX and net GEX ($) plus open interest and volume, per strike."""
    g = c.copy()
    if lo is not None:
        g = g[(g["strike"] >= lo) & (g["strike"] <= hi)]
    out = g.pivot_table(index="strike", columns="type", values=["gex", "openInterest", "volume"],
                        aggfunc="sum", fill_value=0)
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    for col in ("gex_call", "gex_put", "openInterest_call", "openInterest_put", "volume_call",
                "volume_put"):
        if col not in out:
            out[col] = 0.0
    out["gex_net"] = out["gex_call"] + out["gex_put"]
    return out.sort_index()


def total_gex_at(c, ratios, days_ahead=0.0):
    """Total dealer GEX ($ per 1% move) if price were ratio x today's (same volatilities),
    `days_ahead` calendar days from now (expired options drop out)."""
    T = c["T"].to_numpy() - days_ahead / 365
    keep = T > 1 / (365 * 24)
    if not keep.any():
        return np.zeros(len(ratios))
    F0 = c["F"].to_numpy()[keep]
    K = c["strike"].to_numpy()[keep]
    sig = c["iv"].to_numpy()[keep]
    T = T[keep]
    df = c["df"].to_numpy()[keep]
    oi = c["openInterest"].to_numpy()[keep]
    sign = np.where(c["type"].to_numpy()[keep] == "call", 1.0, -1.0)
    ratios = np.asarray(ratios, dtype=float)
    F = F0[None, :] * ratios[:, None]
    gam = b76_gamma(F, K[None, :], T[None, :], sig[None, :], df[None, :])
    return (sign[None, :] * gam * oi[None, :] * MULT * F ** 2 * 0.01).sum(axis=1)


def gamma_profile(c, spot, width=0.08, n=161):
    ratios = np.linspace(1 - width, 1 + width, n)
    return pd.Series(total_gex_at(c, ratios), index=spot * ratios)


def find_flip(profile, spot):
    """Price where total dealer gamma crosses zero, closest to today's price (None if none)."""
    x, y = profile.index.to_numpy(), profile.to_numpy()
    s = np.sign(y)
    idx = np.where(s[:-1] * s[1:] < 0)[0]
    if len(idx) == 0:
        return None
    pts = [x[i] - y[i] * (x[i + 1] - x[i]) / (y[i + 1] - y[i]) for i in idx]
    return float(min(pts, key=lambda p: abs(p - spot)))


def gamma_surface(c, spot, width=0.06, n=61, days=10):
    """Rows: calendar days from now. Columns: hypothetical prices. Values: total GEX ($bn)."""
    ratios = np.linspace(1 - width, 1 + width, n)
    rows = {d: total_gex_at(c, ratios, d) / 1e9 for d in range(0, days + 1)}
    return pd.DataFrame(rows, index=spot * ratios).T


def gex_heatmap(c, spot, width=0.05, max_exp=12):
    g = c[(c["strike"] >= spot * (1 - width)) & (c["strike"] <= spot * (1 + width))]
    exps = sorted(g["expiration"].unique())[:max_exp]
    g = g[g["expiration"].isin(exps)]
    hm = g.pivot_table(index="strike", columns="expiration", values="gex", aggfunc="sum",
                       fill_value=0) / 1e6
    return hm.sort_index(ascending=False)


def strike_step(strikes, spot):
    s = np.sort(np.unique(np.asarray(strikes, dtype=float)))
    s = s[(s > spot * 0.9) & (s < spot * 1.1)]
    if len(s) < 3:
        return None
    return float(np.median(np.diff(s)))


# ----------------------------------------------------------------------------------
# Implied volatility: smile, ATM, skew, term structure, surface
# ----------------------------------------------------------------------------------
def smile(c, expiration):
    g = c[c["expiration"] == expiration]
    F = g["F"].iloc[0]
    s = g.groupby("strike")["iv"].mean()
    return pd.DataFrame({"strike": s.index, "moneyness": s.index / F, "iv": s.to_numpy()})


def term_structure(c):
    """Per expiration: days, forward, ATM IV, 25-delta put and call IV and the skew."""
    rows = []
    for e, g in c.groupby("expiration"):
        F = g["F"].iloc[0]
        T = g["T"].iloc[0]
        s = g.groupby("strike")["iv"].mean()
        if len(s) < 3:
            continue
        atm = float(np.interp(np.log(F), np.log(s.index.to_numpy()), s.to_numpy()))
        p = g[g["type"] == "put"].sort_values("delta")
        cl = g[g["type"] == "call"].sort_values("delta")
        put25 = float(np.interp(-0.25, p["delta"], p["iv"])) if len(p) > 2 else np.nan
        call25 = float(np.interp(0.25, cl["delta"], cl["iv"])) if len(cl) > 2 else np.nan
        rows.append({"expiration": e, "days": int(g["days"].iloc[0]), "T": T, "forward": F,
                     "atm_iv": atm, "put25_iv": put25, "call25_iv": call25,
                     "skew": put25 - call25,
                     "move": F * atm * math.sqrt(max(T, 1 / 365))})
    return pd.DataFrame(rows).sort_values("days").reset_index(drop=True)


def iv_at_days(ts, days, col="atm_iv"):
    t = ts.dropna(subset=[col])
    if t.empty:
        return np.nan
    return float(np.interp(days, t["days"], t[col]))


def iv_surface(c, lo=0.85, hi=1.15, n=31, max_exp=16):
    grid = np.linspace(lo, hi, n)
    rows = {}
    for e, g in sorted(c.groupby("expiration"), key=lambda kv: kv[0])[:max_exp]:
        F = g["F"].iloc[0]
        s = g.groupby("strike")["iv"].mean()
        m = s.index.to_numpy() / F
        inside = (grid >= m.min()) & (grid <= m.max())
        vals = np.interp(grid, m, s.to_numpy())
        vals[~inside] = np.nan
        rows[int(g["days"].iloc[0])] = vals
    return pd.DataFrame(rows, index=grid).T.sort_index()


# ----------------------------------------------------------------------------------
# Key levels
# ----------------------------------------------------------------------------------
def key_levels(c, info, scope_days=None):
    """Everything the plan needs, from options expiring within scope_days (all if None)."""
    spot = info["spot"]
    g = c if scope_days is None else c[c["days"] <= scope_days]
    if g.empty:
        g = c
    prof = gamma_profile(g, spot, width=0.08 if info["ticker"] != "^VIX" else 0.4)
    flip = find_flip(prof, spot)
    # Walls come straight from real open interest: the strike above price with the most call
    # contracts open, and the strike below price with the most put contracts open
    oi = by_strike(g, spot * 0.85, spot * 1.15)
    above, below = oi[oi.index > spot], oi[oi.index < spot]

    def biggest(df, col):
        return (float(df[col].idxmax()), int(df[col].max())) if len(df) and df[col].max() > 0 \
            else (None, 0)
    call_wall, _ = biggest(oi, "openInterest_call")
    put_wall, _ = biggest(oi, "openInterest_put")
    call_above, call_above_oi = biggest(above, "openInterest_call")
    put_below, put_below_oi = biggest(below, "openInterest_put")
    # Biggest net-gamma strikes (estimates) leave out same-day options, whose gamma piles up
    # right at the current price for a few hours
    gw = g[g["days"] >= 1] if (g["days"] >= 1).any() else g
    bs = by_strike(gw, spot * 0.85, spot * 1.15)
    ts = term_structure(c)
    front = ts.iloc[0] if len(ts) else None
    lv = {
        "ticker": info["ticker"], "spot": spot, "asof": str(info["asof"])[:16],
        "net_gex_bn": float(g["gex"].sum()) / 1e9,
        "call_gex_bn": float(g.loc[g["type"] == "call", "gex"].sum()) / 1e9,
        "put_gex_bn": float(g.loc[g["type"] == "put", "gex"].sum()) / 1e9,
        "gamma_at_spot_bn": float(np.interp(spot, prof.index, prof.to_numpy())) / 1e9,
        "flip": flip,
        "call_wall": call_wall, "put_wall": put_wall,
        "call_wall_above": call_above, "put_wall_below": put_below,
        "call_wall_oi": call_above_oi, "put_wall_oi": put_below_oi,
        "call_oi_total": int(g.loc[g["type"] == "call", "openInterest"].sum()),
        "put_oi_total": int(g.loc[g["type"] == "put", "openInterest"].sum()),
        "max_pos_strike": float(bs["gex_net"].idxmax()) if len(bs) else None,
        "max_neg_strike": float(bs["gex_net"].idxmin()) if len(bs) else None,
        "atm_iv_30d": iv_at_days(ts, 30), "skew_30d": iv_at_days(ts, 30, "skew"),
        "atm_iv_front": float(front["atm_iv"]) if front is not None else np.nan,
        "front_days": int(front["days"]) if front is not None else None,
        "front_move": float(front["move"]) if front is not None else np.nan,
        "day_move": spot * iv_at_days(ts, 7) / math.sqrt(252) if len(ts) else np.nan,
    }
    lv["oi_ok"] = oi_ok(c)
    if not lv["oi_ok"]:                 # no open interest: no gamma levels, only volatility
        for k in ("flip", "call_wall", "put_wall", "call_wall_above", "put_wall_below",
                  "max_pos_strike", "max_neg_strike"):
            lv[k] = None
        for k in ("net_gex_bn", "call_gex_bn", "put_gex_bn", "gamma_at_spot_bn"):
            lv[k] = np.nan
    lv["positive_gamma"] = bool(lv["gamma_at_spot_bn"] > 0)
    return lv


# ----------------------------------------------------------------------------------
# Volume profile
# ----------------------------------------------------------------------------------
def nice_step(price):
    raw = price * 0.0005
    for s in (0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 25):
        if s >= raw:
            return s
    return 50


def volume_profile(bars, step=None):
    """Spreads each bar's volume evenly over its high-low range. Returns (profile, levels)
    where levels has the point of control and the 70% value area."""
    if bars.empty or bars["Volume"].sum() <= 0:
        return pd.Series(dtype=float), None
    step = step or nice_step(float(bars["Close"].iloc[-1]))
    lo = math.floor(bars["Low"].min() / step) * step
    hi = math.ceil(bars["High"].max() / step) * step
    edges = np.arange(lo, hi + step, step)
    vol = np.zeros(len(edges))
    for l_, h_, v in zip(bars["Low"].to_numpy(), bars["High"].to_numpy(),
                         bars["Volume"].to_numpy()):
        i0 = int(round((l_ - lo) / step))
        i1 = int(round((h_ - lo) / step))
        i1 = max(i1, i0)
        vol[i0:i1 + 1] += v / (i1 - i0 + 1)
    prof = pd.Series(vol, index=np.round(edges, 6))
    poc_i = int(np.argmax(vol))
    total, inside = vol.sum(), vol[poc_i]
    a, b = poc_i, poc_i
    while inside < 0.7 * total and (a > 0 or b < len(vol) - 1):
        up = vol[b + 1] if b < len(vol) - 1 else -1
        dn = vol[a - 1] if a > 0 else -1
        if up >= dn:
            b += 1
            inside += up
        else:
            a -= 1
            inside += dn
    return prof, {"poc": float(edges[poc_i]), "vah": float(edges[b]), "val": float(edges[a]),
                  "high": float(bars["High"].max()), "low": float(bars["Low"].min())}


def sessions(bars):
    return sorted(set(bars.index.normalize()))


def session_levels(bars):
    """Volume-profile levels for the last complete session and the last 5 sessions."""
    days = sessions(bars)
    if not days:
        return {}
    now = _now_et().tz_localize(None)
    last = days[-1]
    complete = days if (now.normalize() > last or now.hour >= 16) else days[:-1]
    out = {}
    if complete:
        d = complete[-1]
        _, lv = volume_profile(bars[bars.index.normalize() == d])
        if lv:
            out["prev"] = dict(lv, date=str(d.date()))
    if len(complete) >= 2:
        recent = complete[-5:]
        _, lv5 = volume_profile(bars[bars.index.normalize().isin(recent)])
        if lv5:
            out["five"] = dict(lv5, start=str(recent[0].date()), end=str(recent[-1].date()))
    return out


# ----------------------------------------------------------------------------------
# Pre-market plan
# ----------------------------------------------------------------------------------
def _f(x, nd=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:,.{nd}f}"


def plan_lines(lv, vp=None, vix=None, expirations=None, scale=1.0):
    """Plain-English levels to watch. `vp` = volume-profile levels (already in this ticker's
    price units), `vix` = key_levels for ^VIX, `expirations` = list of (date, event)."""
    t, s = lv["ticker"], lv["spot"]
    nd = 0 if s > 1000 else 2
    pos = lv["positive_gamma"]
    if not lv.get("oi_ok", True):
        out = [f"**{t} {_f(s, nd)}**: no open interest from Yahoo yet, so no gamma levels."]
        if vp and vp.get("prev"):
            p = vp["prev"]
            out.append(f"**Last session's volume profile ({p['date']})**: value area "
                       f"{_f(p['val'] * scale, nd)}–{_f(p['vah'] * scale, nd)}, busiest price "
                       f"{_f(p['poc'] * scale, nd)}.")
        if np.isfinite(lv.get("day_move", np.nan)):
            out.append(f"**Expected move for one day:** about ±{_f(lv['day_move'], nd)} "
                       f"(±{lv['day_move'] / s:.1%}).")
        return out
    out = [f"**{t} {_f(s, nd)}**: dealer gamma is **{'positive' if pos else 'negative'}** here "
           f"(estimate: about ${lv['gamma_at_spot_bn']:+.2f}bn per 1% move). "
           + ("Dealers trade against moves, so swings tend to be smaller."
              if pos else "Dealers trade with moves, so swings tend to be bigger.")]
    if lv["flip"]:
        out.append(f"**Gamma flip {_f(lv['flip'], nd)}** (estimate, {lv['flip'] / s - 1:+.1%} "
                   "away): "
                   + ("below it, dealer gamma turns negative." if pos else
                      "above it, dealer gamma turns positive."))
    else:
        out.append("**No gamma flip** (estimate) within 8% of price: gamma stays "
                   f"{'positive' if pos else 'negative'} across that range.")
    out.append(f"**Call wall {_f(lv['call_wall_above'], nd)}**: the strike above price with the "
               f"most call contracts open ({lv.get('call_wall_oi', 0):,}), often resistance. "
               f"**Put wall {_f(lv['put_wall_below'], nd)}**: the strike below price with the most "
               f"put contracts open ({lv.get('put_wall_oi', 0):,}), often support.")
    if lv.get("call_oi_total") and lv.get("put_oi_total"):
        out.append(f"**Open interest:** {lv['put_oi_total']:,} puts vs {lv['call_oi_total']:,} "
                   f"calls (put/call ratio {lv['put_oi_total'] / lv['call_oi_total']:.2f}).")
    if vp and vp.get("prev"):
        p = vp["prev"]
        out.append(f"**Last session's volume profile ({p['date']})**: value area "
                   f"{_f(p['val'] * scale, nd)}–{_f(p['vah'] * scale, nd)}, busiest price "
                   f"{_f(p['poc'] * scale, nd)}; range {_f(p['low'] * scale, nd)}–"
                   f"{_f(p['high'] * scale, nd)}.")
    if np.isfinite(lv.get("day_move", np.nan)):
        out.append(f"**Expected move for one day** from options: about ±{_f(lv['day_move'], nd)} "
                   f"(±{lv['day_move'] / s:.1%}).")
    if np.isfinite(lv.get("atm_iv_30d", np.nan)):
        out.append(f"**Volatility:** 30-day at-the-money {lv['atm_iv_30d']:.1%}; put skew "
                   f"{lv['skew_30d'] * 100:+.1f} points (how much more puts cost than calls).")
    if vix and vix.get("oi_ok", True):
        k = vix.get("max_neg_strike")
        line = f"**VIX {vix['spot']:.2f}**"
        if k:
            line += (f": most negative VIX gamma (estimate) at the {k:g} strike. "
                     + (f"While VIX stays under {k:g}, a calm or falling VIX is more likely; above "
                        "it, VIX moves can speed up." if vix["spot"] < k else
                        f"VIX is above it, where VIX moves can speed up."))
        out.append(line)
    if expirations:
        out.append("**Expirations:** " + "; ".join(f"{e} {d}" for d, e in expirations) + ".")
    cw, pw, fl = lv["call_wall_above"], lv["put_wall_below"], lv["flip"]
    if fl and cw and pw:
        if pos:
            out.append(f"**Common reading** (uses the estimated flip): while price holds above "
                       f"{_f(fl, nd)}, dealers "
                       f"dampen moves and {_f(cw, nd)} tends to act as a ceiling; a break below "
                       f"{_f(fl, nd)} flips gamma negative, where drops toward {_f(pw, nd)} can "
                       "speed up.")
        else:
            out.append(f"**Common reading** (uses the estimated flip): below {_f(fl, nd)}, "
                       "dealers amplify moves, so drops "
                       f"toward {_f(pw, nd)} can speed up; getting back above {_f(fl, nd)} "
                       f"turns gamma positive and usually calms things, with {_f(cw, nd)} above.")
    return out


def money_units(values):
    """Divisor and label that keep dollar GEX numbers readable."""
    m = float(np.nanmax(np.abs(np.asarray(values, dtype=float)))) if len(values) else 0
    for div, lab in ((1e9, "$bn"), (1e6, "$m"), (1e3, "$k")):
        if m >= div:
            return div, lab
    return 1.0, "$"
