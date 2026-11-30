"""
Daily job. GitHub Actions runs this every weekday evening after the US market closes
(see .github/workflows/daily.yml). It:

1. Refreshes macro_data.csv (real GDP and CPI) from FRED
2. Updates the paper-trading tracker (tracker.csv) and today's status (status.json)
3. Writes alert.md when something worth knowing happened. The workflow turns that file into a
   GitHub issue, which GitHub sends to you by email and to the GitHub phone app.

Run it yourself with:  python daily.py
"""
import json
import os
import time

import numpy as np
import pandas as pd
import requests
import yfinance as yf

import lab
import regime_model as rm

HERE = os.path.dirname(os.path.abspath(__file__))
TRACKER_FILE = os.path.join(HERE, "tracker.csv")
STATUS_FILE = os.path.join(HERE, "status.json")
ALERT_FILE = os.path.join(HERE, "alert.md")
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
                return adj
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


def main():
    gdp, cpi, macro_source = refresh_macro()

    own = rm.BUCKETS
    stocks = [t for names in own.values() for t in names]
    tickers = sorted(set(stocks) | set(t for v in lab.ETF_BUCKETS.values() for t in v)
                     | set(lab.BENCHMARKS))
    px = download(tickers + ["^VIX", "^VIX3M", "^IRX"])
    prices = px[[t for t in tickers if t in px and px[t].notna().any()]].dropna(how="all")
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

    with open(STATUS_FILE, "w") as f:
        json.dump(status, f, indent=2)
        f.write("\n")

    if os.path.exists(ALERT_FILE):
        os.remove(ALERT_FILE)
    if alerts:
        first = alerts[0].replace("**", "")
        title = f"Regime model alert {status['date']}: {first}"
        if len(title) > 100:
            title = title[:97].rsplit(" ", 1)[0] + "..."
        lines = [title, "", *[f"- {a}" for a in alerts], "",
                 f"Regime model: **{regime}** · Gamma: **{status['gamma'] or 'n/a'}** · "
                 f"VIX/VIX3M: **{ratio5:.2f}** · GDP/CPI quad: **{status['macro_quad']}**", "",
                 f"Open the site: {SITE}"]
        with open(ALERT_FILE, "w") as f:
            f.write("\n".join(lines) + "\n")
    print(json.dumps({k: status[k] for k in ("date", "regime", "gamma", "fear", "macro_quad")}))
    print("alerts:", alerts)


if __name__ == "__main__":
    main()
