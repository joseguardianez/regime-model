"""Reading typed holdings and tickers, the regime log, the saved-price file's dates and the
re-download of tickers Yahoo leaves out."""
import pandas as pd
import pytest

import app_ui
import lab
import portfolio_tab as pt
import price_cache
import start_tab
from conftest import fake_download


# ---- My portfolio box --------------------------------------------------------------------------
def test_example_holdings_parse():
    df, bad = pt.parse_holdings(pt.EXAMPLE)
    assert bad == []
    assert list(df["Account"]) == ["Main", "Main", "Main", "Roth", "Roth"]
    assert list(df["Ticker"]) == ["QQQ", "NVDA", "CASH", "VOO", "AVGO"]
    qqq = df[df["Ticker"] == "QQQ"].iloc[0]
    assert qqq["Shares"] == 10 and qqq["Cost"] == 480
    assert df[df["Ticker"] == "CASH"].iloc[0]["Dollars"] == 1500


def test_holdings_survive_the_page_link():
    """The holdings live only in the page link (?pf=): writing them there and reading them
    back must give the same holdings."""
    df, _ = pt.parse_holdings(pt.EXAMPLE)
    back, bad = pt.parse_holdings(pt.encode(df).replace(";", "\n"))
    assert bad == []
    pd.testing.assert_frame_equal(df, back)


def test_dollar_amounts_default_account_and_bad_lines():
    df, bad = pt.parse_holdings("VOO $500\nRoth CASH 1,200.50\nnot a holding at all")
    assert list(df["Account"]) == ["My account", "Roth"]
    assert df.iloc[0]["Dollars"] == 500 and pd.isna(df.iloc[0]["Shares"])
    assert df.iloc[1]["Dollars"] == pytest.approx(1200.50)
    assert bad == ["not a holding at all"]


def test_typed_tickers():
    assert app_ui.parse_tickers("tsla, panw  meta,TSLA") == ["TSLA", "PANW", "META"]
    assert app_ui.parse_tickers("") == []
    assert app_ui.yahoo_url("BRK.B") == "https://finance.yahoo.com/quote/BRK-B"


# ---- Regime log --------------------------------------------------------------------------------
def test_call_runs_find_each_change():
    log = pd.DataFrame({"Date": pd.to_datetime(["2026-12-11", "2026-12-14", "2026-12-15",
                                                "2026-12-16"]),
                        "Regime": ["Deflation", "Deflation", "Reflation", "Deflation"]})
    runs = start_tab.call_runs(log)
    assert [r["regime"] for r in runs] == ["Deflation", "Reflation", "Deflation"]
    assert runs[0]["replaced"] == pd.Timestamp("2026-12-15")
    assert runs[-1]["replaced"] is None


def test_grading_a_call():
    """A call is right when its group's stocks beat the other groups' while it stood, with
    equal money in each stock from the close it was saved to the close it changed."""
    days = pd.bdate_range("2026-12-01", periods=4)
    px = pd.DataFrame({"A1": [10, 11, 12, 13], "A2": [20, 20, 20, 30],    # A: +30%, +50%
                       "B1": [10, 10, 10, 20], "B2": [10, 10, 10, 10],    # B: +100%, 0%
                       "C1": [None, 10, 10, 10]}, index=days, dtype=float)  # C1 starts later
    groups = {"A": ["A1", "A2"], "B": ["B1", "B2"], "C": ["C1"]}
    rets = start_tab.group_returns(px, groups, days[0], days[3])
    assert list(rets.index) == ["B", "A"] + ["C"] and rets["A"] == pytest.approx(0.4)
    assert pd.isna(rets["C"])                    # no price at the start: nothing to grade
    assert start_tab.grade_call(px, groups, "B", days[0], days[3])["Right?"] == "Yes"
    graded = start_tab.grade_call(px, groups, "A", days[0], days[3])
    assert graded == {"Right?": "No", "Best group": "B +50.0%", "Called group": "+40.0% (2nd of 3)"}


def test_regime_log_keeps_the_first_call(tmp_path, monkeypatch):
    """A day already in regime_log.csv is never rewritten, and late days sort into place."""
    import daily
    path = tmp_path / "regime_log.csv"
    monkeypatch.setattr(daily, "REGIME_LOG", str(path))
    scores = {"Disinflation": 0.5, "Reflation": 0.3, "Stagflation": 0.4, "Deflation": 0.2}
    daily.log_regime({"date": "2026-12-24", "regime": "Disinflation", "scores": scores})
    daily.log_regime({"date": "2026-12-24", "regime": "Deflation", "scores": scores})
    daily.log_regime({"date": "2026-12-22", "regime": "Deflation", "scores": scores})
    log = pd.read_csv(path)
    assert list(log["Date"]) == ["2026-12-22", "2026-12-24"]
    assert list(log["Regime"]) == ["Deflation", "Disinflation"]


def test_the_live_regime_log_is_well_formed():
    import os
    from conftest import ROOT
    path = os.path.join(ROOT, "regime_log.csv")
    if not os.path.exists(path):
        pytest.skip("no regime log yet")
    log = pd.read_csv(path)
    assert log["Date"].is_unique and log["Date"].is_monotonic_increasing
    assert set(log["Regime"]) <= {"Disinflation", "Reflation", "Stagflation", "Deflation"}


# ---- Saved prices ------------------------------------------------------------------------------
@pytest.mark.parametrize("now, expected", [
    ("2026-12-24 21:00", "2026-12-24"),   # after 8 pm on a trading day: today
    ("2026-12-24 12:00", "2026-12-23"),   # before 8 pm: the day before
    ("2026-12-25 22:00", "2026-12-24"),   # Christmas: market closed
    ("2026-12-28 09:00", "2026-12-24"),   # Monday morning: back to Thursday
])
def test_expected_last_day(now, expected):
    got = price_cache.expected_last_day(pd.Timestamp(now, tz="America/New_York"))
    assert got == pd.Timestamp(expected)


def test_split_saved_prices():
    df = pd.DataFrame({"AAA": [1.0, 2.0, 3.0], "BBB": [None, None, None]},
                      index=pd.bdate_range("2026-01-01", periods=3))
    part, missing = price_cache.split(df, ["AAA", "BBB", "CCC"], "2026-01-02")
    assert list(part.columns) == ["AAA"] and len(part) == 2
    assert missing == ["BBB", "CCC"]
    assert price_cache.split(None, ["AAA"], "2026-01-01") == (None, ["AAA"])


# ---- Yahoo leaving tickers out -----------------------------------------------------------------
def test_fill_missing_downloads_dropped_tickers_again(monkeypatch):
    import yfinance as yf
    monkeypatch.setattr(yf, "download", fake_download)
    full = fake_download(["AAA", "BBB"], start="2026-01-01")["Adj Close"]
    dropped = full[["AAA"]]
    fixed = lab.fill_missing(dropped, ["AAA", "BBB"], "2026-01-01", wait=0)
    pd.testing.assert_series_equal(fixed["BBB"], full["BBB"], check_freq=False)
