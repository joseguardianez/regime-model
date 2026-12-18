"""
Extra data for the site, saved in the repo so the app never has to wait on a slow server.

- cboe_data.csv: daily closes of Cboe's implied-correlation and options-strategy indexes
  (COR1M, PUTY, BXM and so on), the same files the class Tactical tab uses
- oecd_data.csv: the OECD's monthly US leading indicators (CLI, BCI, CCI), averaged into
  GDP+ for the quad forecast, the same series as the class QUADS_USA sheet
- fred_extra.csv: FRED series for the build-your-own-GDP mix (PERMIT, PAYEMS, AMTMNO,
  CSUSHPISA, POLVOILUSDM) plus the full history of CPI

GitHub Actions runs this every weekday evening (see .github/workflows/daily.yml) and commits
the files. If a source doesn't answer, the old copy of that series is kept.

Run it yourself with:  python data_sources.py
"""
import io
import os
import sys
import time

import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
CBOE_FILE = os.path.join(HERE, "cboe_data.csv")
OECD_FILE = os.path.join(HERE, "oecd_data.csv")
FRED_FILE = os.path.join(HERE, "fred_extra.csv")
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"}

# ---- Cboe ------------------------------------------------------------------------------------
CBOE_URLS = ["https://cdn.cboe.com/api/global/us_indices/daily_prices/{}_History.csv",
             "https://cdn-api.cboe.com/api/global/us_indices/daily_prices/{}_History.csv"]
CBOE_HEADERS = {**UA, "Accept": "text/csv,*/*", "Referer": "https://www.cboe.com/",
                "Origin": "https://www.cboe.com"}
CBOE_START = "2006-01-03"
CBOE_SERIES = {
    "COR1M": ("Implied correlation, 1 month",
              "How much traders expect the S&P 500's biggest stocks to move together over the "
              "next month (0-100). It jumps when everything sells off at once."),
    "COR3M": ("Implied correlation, 3 months", "The same idea over the next 3 months."),
    "COR10D": ("Implied correlation, 10 days", "The same idea over the next 10 trading days."),
    "COR30D": ("Implied correlation, 30 days", "The same idea, fixed 30-day horizon."),
    "COR70D": ("Implied correlation, 70 days", "The same idea, fixed 70-day horizon."),
    "COR90D": ("Implied correlation, 90 days", "The same idea, fixed 90-day horizon."),
    "LTV": ("Left-tail volatility",
            "The price of protection against a crash: implied volatility of far "
            "out-of-the-money S&P 500 puts."),
    "PUTY": ("PutWrite, weekly",
             "Value of a strategy that sells S&P 500 puts every week and holds T-bills. "
             "The index used in the class 139 final."),
    "PUT": ("PutWrite, monthly", "The same strategy, selling a put each month."),
    "PPUT": ("Protective put",
             "Holding the S&P 500 and buying a 5% out-of-the-money put each month."),
    "BXM": ("BuyWrite", "Holding the S&P 500 and selling a covered call each month."),
    "RXM": ("Risk reversal",
            "Holding the S&P 500, buying a put and selling a call each month."),
    "CNDR": ("Iron condor", "Selling S&P 500 out-of-the-money puts and calls each month."),
}
COR_SERIES = ["COR1M", "COR3M", "COR10D", "COR30D", "COR70D", "COR90D"]

# ---- OECD ------------------------------------------------------------------------------------
OECD_URL = ("https://sdmx.oecd.org/public/rest/data/OECD.SDD.STES,DSD_STES@DF_CLI,/"
            "USA.M.LI+BCICP+CCICP........?startPeriod=1955-01&format=csvfile")
OECD_NAMES = {"LI": "CLI", "BCICP": "BCI", "CCICP": "CCI"}

# ---- FRED ------------------------------------------------------------------------------------
FRED_URLS = ["https://fred.stlouisfed.org/graph/fredgraph.csv?id={}",
             "https://fred.stlouisfed.org/data/{}.txt"]
FRED_EXTRA = {
    "PERMIT": "Building permits (thousands of units)",
    "PAYEMS": "Jobs: total nonfarm payrolls (thousands)",
    "AMTMNO": "Manufacturers' new orders (millions of $)",
    "CSUSHPISA": "Case-Shiller US home price index",
    "POLVOILUSDM": "Global price of olive oil ($ per tonne)",
    "CPIAUCSL": "Consumer price index (CPI-U)",
}


def get(url, timeout=(10, 40), tries=2, headers=UA):
    err = None
    for attempt in range(tries):
        try:
            r = requests.get(url, headers=headers, timeout=timeout)
            r.raise_for_status()
            return r.text
        except Exception as e:
            err = e
            if attempt + 1 < tries:
                time.sleep(3)
    raise RuntimeError(f"{url.split('/')[2]}: {type(err).__name__}")


def log(msg):
    print(msg, flush=True)


def parse_cboe(text, ticker):
    """Cboe's history file: DATE,OPEN,HIGH,LOW,CLOSE or DATE,<TICKER>."""
    df = pd.read_csv(io.StringIO(text))
    df.columns = [c.strip().upper() for c in df.columns]
    col = "CLOSE" if "CLOSE" in df.columns else ticker if ticker in df.columns else df.columns[-1]
    s = pd.Series(pd.to_numeric(df[col], errors="coerce").values,
                  index=pd.to_datetime(df["DATE"], format="%m/%d/%Y", errors="coerce"))
    s = s[s.index.notna() & (s > 0)]
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s.loc[CBOE_START:].rename(ticker)


def fetch_cboe(ticker, timeout=(10, 40), tries=1):
    """One Cboe index, trying both of Cboe's download addresses."""
    errors = []
    for url in CBOE_URLS:
        try:
            s = parse_cboe(get(url.format(ticker), timeout, tries, CBOE_HEADERS), ticker)
            if len(s) > 20:
                return s
            errors.append("no data")
        except Exception as err:
            errors.append(str(err))
    raise RuntimeError("; ".join(errors))


def parse_oecd(text):
    df = pd.read_csv(io.StringIO(text))
    df = df[(df["REF_AREA"] == "USA") & (df["ADJUSTMENT"] == "AA")
            & (df["TRANSFORMATION"] == "IX") & df["MEASURE"].isin(list(OECD_NAMES))]
    df = df.assign(date=pd.to_datetime(df["TIME_PERIOD"] + "-01"),
                   name=df["MEASURE"].map(OECD_NAMES))
    wide = df.pivot_table(index="date", columns="name", values="OBS_VALUE", aggfunc="last")
    return wide.reindex(columns=list(OECD_NAMES.values())).sort_index()


def fetch_oecd():
    return parse_oecd(get(OECD_URL, timeout=(15, 120)))


def parse_fred(text):
    import re
    rows = re.findall(r"^(\d{4}-\d{2}-\d{2})[,\s]+(-?\d+(?:\.\d+)?)\s*$", text, flags=re.M)
    s = pd.Series([float(v) for _, v in rows], index=pd.to_datetime([d for d, _ in rows]))
    return s[~s.index.duplicated()].sort_index()


def fetch_fred(series_id):
    errors = []
    for url in FRED_URLS:
        try:
            s = parse_fred(get(url.format(series_id), timeout=(10, 30), tries=1))
            if len(s) > 20:
                return s
            errors.append("no data")
        except Exception as err:
            errors.append(str(err))
    raise RuntimeError(f"FRED {series_id}: " + "; ".join(errors))


BLS_BACKUP = {"PAYEMS": "CES0000000001", "CPIAUCSL": "CUSR0000SA0"}


def fetch_bls(bls_id):
    """The last ~3 years of a BLS series from the free public API (no key needed)."""
    r = requests.get(f"https://api.bls.gov/publicAPI/v2/timeseries/data/{bls_id}",
                     headers=UA, timeout=(10, 60))
    r.raise_for_status()
    rows = r.json()["Results"]["series"][0]["data"]
    s = pd.Series({pd.Timestamp(int(d["year"]), int(d["period"][1:]), 1): float(d["value"])
                   for d in rows if d["period"].startswith("M") and d["period"] != "M13"
                   and d["value"].replace(".", "", 1).isdigit()})
    if s.empty:
        raise RuntimeError("no data")
    return s.sort_index()


# ---- Saved copies ----------------------------------------------------------------------------
def load_cboe():
    """Saved Cboe closes, one column per ticker (empty DataFrame if there's no file yet)."""
    if not os.path.exists(CBOE_FILE):
        return pd.DataFrame()
    return pd.read_csv(CBOE_FILE, index_col=0, parse_dates=True).sort_index()


def load_oecd():
    if not os.path.exists(OECD_FILE):
        return pd.DataFrame(columns=list(OECD_NAMES.values()))
    return pd.read_csv(OECD_FILE, index_col=0, parse_dates=True).sort_index()


def load_fred_extra():
    """Saved FRED series as a dict of Series."""
    if not os.path.exists(FRED_FILE):
        return {}
    df = pd.read_csv(FRED_FILE, parse_dates=["date"])
    return {sid: g.set_index("date")["value"].sort_index() for sid, g in df.groupby("series")}


def merge(old, new):
    """New values win; dates only in the old copy are kept."""
    if old is None or len(old) == 0:
        return new
    return new.combine_first(old)


def refresh():
    report = []
    # Cboe
    old = load_cboe()
    cols, failed = {}, 0
    for tk in CBOE_SERIES:
        try:
            if failed >= 2 and not cols:
                raise RuntimeError("skipped: Cboe isn't answering")
            s = fetch_cboe(tk)
            cols[tk] = merge(old[tk].dropna() if tk in old else None, s)
            report.append(f"{tk}: {len(s)} days through {s.index[-1]:%Y-%m-%d}")
        except Exception as err:
            failed += 1
            if tk in old:
                cols[tk] = old[tk].dropna()
            report.append(f"{tk}: kept saved copy ({err})")
        log(report[-1])
    if cols:
        out = pd.DataFrame(cols).sort_index()
        out.index.name = "Date"
        out.round(4).to_csv(CBOE_FILE, date_format="%Y-%m-%d", lineterminator="\n")
    # OECD
    try:
        new = fetch_oecd()
        merge(load_oecd(), new).round(4).to_csv(OECD_FILE, index_label="date",
                                                date_format="%Y-%m-%d", lineterminator="\n")
        report.append(f"OECD CLI/BCI/CCI: through {new.dropna(how='all').index[-1]:%Y-%m}")
    except Exception as err:
        report.append(f"OECD: kept saved copy ({err})")
    log(report[-1])
    # FRED (it usually times out from GitHub's servers; then BLS for jobs and CPI)
    saved = load_fred_extra()
    series, fred_ok = {}, None
    for sid in FRED_EXTRA:
        try:
            if fred_ok is False:
                raise RuntimeError("skipped: FRED isn't answering")
            series[sid] = merge(saved.get(sid), fetch_fred(sid))
            fred_ok = True
            report.append(f"{sid}: FRED, through {series[sid].index[-1]:%Y-%m}")
        except Exception as err:
            fred_ok = fred_ok or False
            series[sid] = saved.get(sid)
            msg = f"{sid}: kept saved copy ({err})"
            if sid in BLS_BACKUP:
                try:
                    series[sid] = merge(saved.get(sid), fetch_bls(BLS_BACKUP[sid]))
                    msg = f"{sid}: BLS, through {series[sid].index[-1]:%Y-%m}"
                except Exception as err2:
                    msg += f"; BLS failed too ({err2})"
            report.append(msg)
            if series[sid] is None:
                del series[sid]
        log(report[-1])
    if series:
        rows = [(d.strftime("%Y-%m-%d"), sid, v) for sid, s in series.items() for d, v in s.items()]
        pd.DataFrame(rows, columns=["date", "series", "value"]).to_csv(
            FRED_FILE, index=False, float_format="%.4f", lineterminator="\n")
    return report


if __name__ == "__main__":
    refresh()
    sys.exit(0)
