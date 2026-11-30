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
import yfinance as yf

import lab
import regime_model as rm

HERE = os.path.dirname(os.path.abspath(__file__))
TRACKER_FILE = os.path.join(HERE, "tracker.csv")
STATUS_FILE = os.path.join(HERE, "status.json")
ALERT_FILE = os.path.join(HERE, "alert.md")
SITE = "https://jose-regime-model.streamlit.app"


def refresh_macro():
    """Update macro_data.csv from FRED. Falls back to the saved copy if FRED is down."""
    try:
        gdp, cpi = lab.fetch_fred("GDPC1"), lab.fetch_fred("CPIAUCSL")
        rows = [(d, sid, v) for sid, s in (("GDPC1", gdp), ("CPIAUCSL", cpi))
                for d, v in s.loc["2000-01-01":].items()]
        out = pd.DataFrame(rows, columns=["date", "series", "value"])
        out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
        out.to_csv(lab.SAVED_MACRO, index=False, float_format="%.3f", lineterminator="\n")
        return gdp, cpi, "FRED"
    except Exception as err:
        print("FRED unavailable, using the saved copy:", err)
        gdp, cpi = lab.saved_macro()
        return gdp, cpi, "saved copy"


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
