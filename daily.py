"""
Daily job. GitHub Actions runs this every weekday evening after the US market closes
(see .github/workflows/daily.yml). It:

1. Refreshes macro_data.csv (real GDP and CPI) from FRED
2. Updates the paper-trading tracker (tracker.csv), today's status (status.json) and the
   regime log (regime_log.csv: one row per day, never rewritten once saved)
3. Writes alert.md when something worth knowing happened. The workflow turns that file into a
   GitHub issue, which GitHub sends to you by email and to the GitHub phone app.

Every weekday morning before the open it also runs with --plan: it downloads the option
chains for SPY, QQQ, SPX and VIX, works out the levels to watch (gamma flip, call and put
walls, volume-profile levels, expected move), saves them to levels_history.csv and
gex_history.csv, and writes plan.md, which the workflow posts to the "Daily pre-market plan"
issue so GitHub emails it to you.

Run it yourself with:  python daily.py          (evening update)
                       python daily.py --plan   (pre-market plan)
"""
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import requests
import yfinance as yf

import cboe
import data_sources as ds
import lab
import options_lab as ol
import regime_model as rm

HERE = os.path.dirname(os.path.abspath(__file__))
TRACKER_FILE = os.path.join(HERE, "tracker.csv")
STATUS_FILE = os.path.join(HERE, "status.json")
REGIME_LOG = os.path.join(HERE, "regime_log.csv")
ALERT_FILE = os.path.join(HERE, "alert.md")
PLAN_FILE = os.path.join(HERE, "plan.md")
LEVELS_FILE = os.path.join(HERE, "levels_history.csv")
GEX_FILE = os.path.join(HERE, "gex_history.csv")
PLAN_TICKERS = ["SPY", "QQQ", "^SPX", "^VIX"]
SITE = "https://jose-regime-model.streamlit.app"


def fred_series(series_id, timeout=30):
    """A FRED series, trying both FRED addresses (FRED often times out from cloud servers)."""
    errors = []
    for url in lab.FRED_URLS:
        try:
            r = requests.get(url.format(series_id), headers=lab.UA, timeout=timeout)
            r.raise_for_status()
            s = lab.parse_fred(r.text)
            if len(s) > 20:
                return s
            errors.append("no data")
        except Exception as err:
            errors.append(type(err).__name__)
    raise RuntimeError("; ".join(errors))


def bls_cpi():
    """Same numbers as FRED's CPIAUCSL, straight from the Bureau of Labor Statistics
    (series CUSR0000SA0, CPI-U seasonally adjusted). The free API gives about 3 years."""
    r = requests.get("https://api.bls.gov/publicAPI/v2/timeseries/data/CUSR0000SA0",
                     headers=lab.UA, timeout=60)
    r.raise_for_status()
    rows = r.json()["Results"]["series"][0]["data"]
    s = pd.Series({pd.Timestamp(int(d["year"]), int(d["period"][1:]), 1): float(d["value"])
                   for d in rows if d["period"].startswith("M") and d["period"] != "M13"
                   and d["value"].replace(".", "", 1).isdigit()})
    return s.sort_index()


def bea_gdp():
    """Same numbers as FRED's GDPC1, straight from the Bureau of Economic Analysis's quarterly
    data file (series A191RX: real GDP, millions of chained dollars, so divide by 1,000)."""
    r = requests.get("https://apps.bea.gov/national/Release/TXT/NipaDataQ.txt",
                     headers=lab.UA, timeout=180)
    r.raise_for_status()
    vals = {}
    for line in r.text.splitlines():
        if line.startswith("A191RX,"):
            _, period, value = line.split(",", 2)
            year, q = period.split("Q")
            vals[pd.Timestamp(int(year), 3 * int(q) - 2, 1)] = \
                float(value.strip().strip('"').replace(",", "")) / 1000
    if len(vals) < 20:
        raise RuntimeError("no GDP rows in the BEA file")
    return pd.Series(vals).sort_index()


def merge_new(saved, fresh):
    """Saved history plus the fresh numbers (fresh wins where they overlap, which picks up
    revisions). Refuses data that doesn't line up with the saved copy."""
    both = saved.index.intersection(fresh.index)
    if len(both) and ((fresh[both] / saved[both] - 1).abs().median() > 0.02):
        raise RuntimeError("backup data doesn't match the saved copy")
    return pd.concat([saved[~saved.index.isin(fresh.index)], fresh]).sort_index()


def refresh_macro():
    """Update macro_data.csv: FRED first; if FRED doesn't answer, BEA (GDP) and BLS (CPI);
    if those fail too, keep the saved copy."""
    saved = dict(zip(("GDPC1", "CPIAUCSL"), lab.saved_macro()))
    backups = {"GDPC1": ("BEA", bea_gdp), "CPIAUCSL": ("BLS", bls_cpi)}
    series, sources = {}, []
    for sid in ("GDPC1", "CPIAUCSL"):
        try:
            series[sid] = fred_series(sid)
            sources.append(f"{sid}: FRED")
            continue
        except Exception as err:
            print(f"FRED {sid} didn't answer ({err}), trying {backups[sid][0]}")
        try:
            series[sid] = merge_new(saved[sid], backups[sid][1]())
            sources.append(f"{sid}: {backups[sid][0]}")
        except Exception as err:
            print(f"{backups[sid][0]} failed too ({err}), keeping the saved copy")
            series[sid] = saved[sid]
            sources.append(f"{sid}: saved copy")
    rows = [(d, sid, v) for sid in ("GDPC1", "CPIAUCSL")
            for d, v in series[sid].loc["2000-01-01":].items()]
    out = pd.DataFrame(rows, columns=["date", "series", "value"])
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    out.to_csv(lab.SAVED_MACRO, index=False, float_format="%.3f", lineterminator="\n")
    print("Economic data:", ", ".join(sources))
    return series["GDPC1"], series["CPIAUCSL"], ", ".join(sources)


def download(tickers, start="2005-01-01", tries=3):
    for attempt in range(tries):
        try:
            data = yf.download(tickers, start=start, auto_adjust=False, progress=False)
            adj = data["Adj Close"]
            if len(adj.dropna(how="all")) > 1000:
                return lab.fill_missing(adj, tickers, start)
        except Exception as err:
            print("Download failed:", err)
        time.sleep(20 * (attempt + 1))
    raise RuntimeError("Couldn't download prices from Yahoo Finance")


def next_business_days(day, n):
    hol = set(lab.NYSEHolidays().holidays(day, day + pd.Timedelta(days=20)))
    out, d = [], day
    while len(out) < n:
        d += pd.Timedelta(days=1)
        if d.weekday() < 5 and d not in hol:
            out.append(d)
    return out


def clean(x):
    """JSON-safe numbers (no NaN, no numpy types)."""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if not math.isfinite(float(x)) else round(float(x), 4)
    return x


def save_rows(path, rows, keys):
    """Append rows to a CSV, replacing any earlier rows for the same date and ticker."""
    new = pd.DataFrame(rows)
    if new.empty:
        return
    if os.path.exists(path):
        old = pd.read_csv(path)
        same = ["date", "ticker"]
        old = old[~old.set_index(same).index.isin(new.set_index(same).index)]
        new = pd.concat([old, new], ignore_index=True)
    new.sort_values(keys).to_csv(path, index=False, float_format="%.4f", lineterminator="\n")


def build_plan(force=False):
    """Plan from today's option chains and the last sessions' volume. Yahoo only shows open
    interest during market hours, so this posts only when real open interest is there, and
    only once a day (unless force=True)."""
    now = pd.Timestamp.now(tz="America/New_York")
    today = now.normalize().tz_localize(None)
    date = f"{today:%Y-%m-%d}"
    status = {}
    if os.path.exists(STATUS_FILE):
        with open(STATUS_FILE) as f:
            status = json.load(f)
    done = status.get("plan", {})
    if not force and done.get("date") == date and done.get("valid"):
        print("Today's plan was already posted.")
        return
    chains, levels = {}, {}
    for t in PLAN_TICKERS:
        try:
            chain, info = ol.fetch_chain(t, max_days=45, max_expirations=20 if t == "^SPX" else 24)
            c = ol.prepare(chain, info)
            chains[t], levels[t] = (c, info), ol.key_levels(c, info)
        except Exception as err:
            print(f"Options for {t} failed: {err}")
    if not levels:
        raise RuntimeError("No option chains downloaded")
    if not any(levels[t]["oi_ok"] for t in levels if t != "^VIX"):
        print("Yahoo isn't showing open interest yet (it reports zero before the open). "
              "No plan this run; the next run will try again.")
        return
    cal = lab.expiration_calendar(today.year, today.year + 1)
    soon = cal[(cal["Date"] >= today) & (cal["Date"] <= today + pd.Timedelta(days=4))]
    soon = [(f"{d:%a %b %d}", e) for d, e in zip(soon["Date"], soon["Event"])]
    bars = {}
    for t in ("SPY", "QQQ"):
        try:
            bars[t] = ol.fetch_bars(t, days=10)
        except Exception as err:
            print(f"Bars for {t} failed: {err}")
    vix = levels.get("^VIX")
    lines, hist_rows, gex_rows = {}, [], []
    for t, (c, info) in chains.items():
        lv = levels[t]
        if not lv["oi_ok"]:
            print(f"{t}: no open interest yet, left out")
            continue
        vp, scale = {}, 1.0
        etf = ol.INDEX_ETF.get(t, t)
        if t != "^VIX" and etf in bars and len(bars[etf]):
            vp = ol.session_levels(bars[etf])
            scale = info["spot"] / float(bars[etf]["Close"].iloc[-1]) if etf != t else 1.0
        if t != "^VIX":
            lines[t] = ol.plan_lines(lv, vp, vix, soon, scale)
        prev = vp.get("prev", {})
        hist_rows.append({
            "date": date, "ticker": t, "spot": lv["spot"], "flip": lv["flip"],
            "call_wall": lv["call_wall_above"], "put_wall": lv["put_wall_below"],
            "max_pos_strike": lv["max_pos_strike"], "max_neg_strike": lv["max_neg_strike"],
            "net_gex_bn": lv["net_gex_bn"], "gamma_at_spot_bn": lv["gamma_at_spot_bn"],
            "atm_iv_30d": lv["atm_iv_30d"], "skew_30d": lv["skew_30d"],
            "day_move": lv["day_move"],
            "vah": prev.get("vah", np.nan) * scale, "val": prev.get("val", np.nan) * scale,
            "poc": prev.get("poc", np.nan) * scale})
        width = 0.6 if t == "^VIX" else (0.04 if t == "^SPX" else 0.05)
        bs = ol.by_strike(c, info["spot"] * (1 - width), info["spot"] * (1 + width))
        gex_rows += [{"date": date, "ticker": t, "strike": k, "gex_net_m": v / 1e6}
                     for k, v in bs["gex_net"].items()]
    save_rows(LEVELS_FILE, hist_rows, ["date", "ticker"])
    save_rows(GEX_FILE, gex_rows, ["date", "ticker", "strike"])

    status["plan"] = clean({"date": date, "made": f"{now:%Y-%m-%d %H:%M} ET", "lines": lines,
                            "levels": {t: lv for t, lv in levels.items() if lv["oi_ok"]},
                            "valid": True})
    with open(STATUS_FILE, "w") as f:
        json.dump(status, f, indent=2)
        f.write("\n")

    when = "Pre-market" if now.hour < 9 or (now.hour == 9 and now.minute < 30) else "Opening"
    md = [f"## {when} plan for {today:%A, %B %d, %Y} ({now:%H:%M} New York time)", ""]
    for t, ls in lines.items():
        md += [f"### {t}", *[f"- {x}" for x in ls], ""]
    md += ["Levels from Yahoo option chains (open interest from the last close) and the last "
           "sessions' 5-minute volume. Rules-based summary.",
           "", f"Charts: {SITE}/?tab=Warning+signals&ws=Options+levels"]
    with open(PLAN_FILE, "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


def log_regime(status):
    """Add tonight's call to regime_log.csv. A day that's already in the log keeps its first
    saved call, so the log only records what the model said at the time."""
    row = {"Date": status["date"], "Regime": status["regime"],
           **{r: status["scores"][r] for r in rm.REGIMES},
           "Saved (New York time)": f"{pd.Timestamp.now(tz='America/New_York'):%Y-%m-%d %H:%M}"}
    log = (pd.read_csv(REGIME_LOG, dtype=str) if os.path.exists(REGIME_LOG)
           else pd.DataFrame(columns=list(row)))
    if row["Date"] in set(log["Date"]):
        return
    log = pd.concat([log, pd.DataFrame([row])], ignore_index=True).sort_values("Date")
    log.to_csv(REGIME_LOG, index=False, lineterminator="\n")


def main():
    gdp, cpi, macro_source = refresh_macro()

    own = rm.BUCKETS
    stocks = [t for names in own.values() for t in names]
    tickers = sorted(set(stocks) | set(t for v in lab.ETF_BUCKETS.values() for t in v)
                     | set(lab.BENCHMARKS))
    px = download(tickers + ["^VIX", "^VIX3M", "^IRX"])
    prices = px[[t for t in tickers if t in px and px[t].notna().any()]].dropna(how="all")
    missing = [t for t in stocks if t not in prices]
    if missing:
        raise RuntimeError(f"Yahoo had no prices for {', '.join(missing)}, even one at a time. "
                           "The regime vote needs all 20 stocks, so nothing was updated.")
    index = prices.index
    vix = px["^VIX"].reindex(index).ffill()
    cash = lab.tbill_daily(px["^IRX"], index)
    quad = lab.quad_for_dates(index)

    extras = {"vix_ratio": vix / px["^VIX3M"].reindex(index).ffill(),
              "week_after": lab.expiration_flags(index, lab.expiration_calendar(
                  2005, index[-1].year + 1))["week_after"]}
    gex_note = ""
    try:
        gx = lab.fetch_gex()
        extras["gex"] = gx["gex"]
    except Exception as err:
        gx, gex_note = None, f"gamma data unavailable ({type(err).__name__})"
    extras["macro"], macro_detail = lab.macro_quads(gdp, cpi, index)

    # 1. Paper tracker
    nav, holdings, _ = lab.paper_tracker(prices, quad, own, cash, extras)
    nav.round(2).to_csv(TRACKER_FILE, index_label="Date", lineterminator="\n")

    # 2. Today's readings
    model_px = prices[stocks].loc[rm.START:]
    vix_by_stock = pd.DataFrame({t: vix.loc[rm.START:] for t in stocks})
    _, _, score, winner_num = rm.build_regimes(model_px, vix_by_stock)
    last = winner_num.dropna().index[-1]
    regime = rm.REGIMES[int(winner_num.loc[last]) - 1]
    ratio5 = float(extras["vix_ratio"].rolling(5).mean().dropna().iloc[-1])
    mq = macro_detail.dropna(subset=["Macro quad"]).iloc[-1]
    cal = lab.expiration_calendar(index[-1].year, index[-1].year + 1)
    soon_days = next_business_days(index[-1], 2)
    upcoming = cal[cal["Date"] > index[-1]].head(6)
    soon = cal[(cal["Date"] > index[-1]) & (cal["Date"] <= soon_days[-1])]
    status = {
        "date": f"{index[-1]:%Y-%m-%d}",
        "regime": regime,
        "scores": {r: round(float(score.loc[last, r]), 3) for r in rm.REGIMES},
        "gex_bn": None if gx is None else round(float(gx["gex"].iloc[-1]) / 1e9, 2),
        "gex_date": None if gx is None else f"{gx.index[-1]:%Y-%m-%d}",
        "gamma": None if gx is None else ("negative" if gx["gex"].iloc[-1] < 0 else "positive"),
        "vix_vs_vix3m_5d": round(ratio5, 3),
        "fear": ratio5 > 1,
        "macro_quad": rm.REGIMES[int(mq["Macro quad"]) - 1],
        "macro_source": macro_source,
        "upcoming_expirations": [{"date": f"{d:%Y-%m-%d}", "event": e}
                                 for d, e in zip(upcoming["Date"], upcoming["Event"])],
        "holdings": holdings,
        "tracker": {c: round(float(nav[c].iloc[-1]), 2) for c in nav} if len(nav) else {},
        "notes": [n for n in (gex_note,) if n],
    }
    # COR1M early warning: implied correlation rising while the stock vote says quad 1 or 2
    # (cboe_data.csv is refreshed by data_sources.py just before this runs)
    try:
        cb = ds.load_cboe()
        z = cboe.z_10d(cb["COR1M"]).dropna()
        comp = cboe.composite(cb).dropna()
        status.update({
            "cor1m": round(float(cb["COR1M"].dropna().iloc[-1]), 2),
            "cor1m_date": f"{z.index[-1]:%Y-%m-%d}",
            "cor1m_z": round(float(z.iloc[-1]), 2),
            "cor_composite": round(float(comp.iloc[-1]), 2),
            "early_warning": bool(z.iloc[-1] > 0 and int(winner_num.loc[last]) in (1, 2)),
        })
    except Exception as err:
        status["notes"].append(f"Cboe data unavailable ({type(err).__name__})")

    # 3. Alerts: compare with yesterday's status
    prev = {}
    if os.path.exists(STATUS_FILE):
        with open(STATUS_FILE) as f:
            prev = json.load(f)
    alerts = []
    if not prev:
        alerts.append("Alerts are on: you'll get one whenever something here changes.")
    else:
        if prev.get("regime") != regime:
            alerts.append(f"**Regime flipped:** {prev.get('regime')} → **{regime}**.")
        if status["gamma"] and prev.get("gamma") and prev["gamma"] != status["gamma"]:
            alerts.append(f"**Dealer gamma turned {status['gamma']}** (GEX {status['gex_bn']} bn). "
                          + ("Expect bigger swings." if status["gamma"] == "negative"
                             else "Swings usually calm down."))
        if prev.get("fear") is not None and prev["fear"] != status["fear"]:
            alerts.append("**VIX rose above VIX3M** (5-day average): short-term fear is high. "
                          "The Lab's Fear buy rule goes fully invested here."
                          if status["fear"] else "**VIX fell back below VIX3M**: fear has eased.")
        old_pick = sorted(prev.get("holdings", {}).get("Lab's optimized pick", {}).get("buckets", {}))
        new_pick = sorted(holdings["Lab's optimized pick"]["buckets"])
        if old_pick and old_pick != new_pick:
            alerts.append(f"**The Lab's optimized pick changed:** {', '.join(old_pick)} → "
                          f"**{', '.join(new_pick)}**.")
        if status.get("early_warning") is not None and \
                bool(prev.get("early_warning")) != status["early_warning"]:
            alerts.append(
                f"**Early warning ON:** implied correlation is rising (COR1M Z-score 10'd "
                f"{status['cor1m_z']:+.1f}) while the stock vote still says {regime}."
                if status["early_warning"] else
                f"**Early warning off:** COR1M's Z-score 10'd is {status['cor1m_z']:+.1f} "
                f"(the stock vote says {regime}).")
        if prev.get("macro_quad") and prev["macro_quad"] != status["macro_quad"]:
            alerts.append(f"**GDP/CPI quad changed:** {prev['macro_quad']} → "
                          f"**{status['macro_quad']}**.")
    already = set(prev.get("expirations_alerted", []))
    for d, e in zip(soon["Date"], soon["Event"]):
        key = f"{d:%Y-%m-%d} {e}"
        if key not in already:
            alerts.append(f"**{e} on {d:%a %b %d}.**")
            already.add(key)
    status["expirations_alerted"] = sorted(already)[-20:]

    if prev.get("plan"):
        status["plan"] = prev["plan"]
    with open(STATUS_FILE, "w") as f:
        json.dump(status, f, indent=2)
        f.write("\n")
    try:
        log_regime(status)
    except Exception as err:
        print(f"Couldn't add today's call to {REGIME_LOG}: {err}")

    if os.path.exists(ALERT_FILE):
        os.remove(ALERT_FILE)
    if alerts:
        first = alerts[0].replace("**", "")
        title = f"Regime model alert {status['date']}: {first}"
        if len(title) > 100:
            title = title[:97].rsplit(" ", 1)[0] + "..."
        lines = [title, "", *[f"- {a}" for a in alerts], "",
                 f"Regime model: **{regime}** · Gamma: **{status['gamma'] or 'n/a'}** · "
                 f"VIX/VIX3M: **{ratio5:.2f}** · GDP/CPI quad: **{status['macro_quad']}**"
                 + (f" · COR1M Z-score 10'd: **{status['cor1m_z']:+.1f}**"
                    if status.get("cor1m_z") is not None else ""), "",
                 f"Open the site: {SITE}"]
        with open(ALERT_FILE, "w") as f:
            f.write("\n".join(lines) + "\n")
    print(json.dumps({k: status[k] for k in ("date", "regime", "gamma", "fear", "macro_quad")}))
    print("alerts:", alerts)


if __name__ == "__main__":
    if "--plan" in sys.argv:
        build_plan(force="--force" in sys.argv)
    else:
        main()
