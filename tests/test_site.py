"""Open every tab and sub-tab of the website (offline, with made-up prices) and check that it
draws without errors and shows its main sections. Uses Streamlit's own test runner."""
import os

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from conftest import ROOT

APP = os.path.join(ROOT, "streamlit_app.py")
PORTFOLIO = "Main QQQ 10 @480;Main NVDA 15;Main CASH 1500;Roth VOO 3;Roth SCHD 20"

PAGES = {   # link settings -> headings the page must show
    "tab=Start here": ["Live track record", "Every regime change since going live"],
    "tab=Regime model": ["Lag test"],
    f"tab=My portfolio&pf={PORTFOLIO}": ["Track record of the calls", "1. Your accounts now"],
    "tab=Warning signals&ws=Signals": ["Signal scorecard", "Combined warning score"],
    "tab=Warning signals&ws=Options levels": [],
    "tab=Macro": ["1. Top-down vs bottom-up", "2. Build your own GDP"],
    "tab=Add tickers": ["Current buckets"],
    "tab=Backtest&bt=Backtest": ["1. Strategy results", "3. Is it robust, or just luck?"],
    "tab=Backtest&bt=Lab": ["4. Optimizer", "6. ML everything (retrained every night)"],
    "tab=Tracker": [],
    "tab=Lab": ["4. Optimizer"],                        # old link to the Lab still works
}


def open_page(link):
    at = AppTest.from_file(APP, default_timeout=600)
    for part in link.split("&"):
        key, value = part.split("=", 1)
        at.query_params[key] = value
    return at.run()


@pytest.mark.parametrize("link", list(PAGES))
def test_page_opens_without_errors(offline, link):
    at = open_page(link)
    assert not at.exception, [e.value for e in at.exception]
    # option chains can't download offline; that page says so in a box, which is expected
    errors = [e.value for e in at.error if not e.value.startswith("Couldn't load options")]
    assert not errors, errors
    headings = [h.value for h in at.subheader]
    for want in PAGES[link]:
        assert want in headings, (want, headings)


def test_sidebar_changes_and_reset(offline):
    """Editing a bucket, changing the smoothing and resetting the buckets all still work."""
    at = open_page("tab=Regime model")
    at.text_input(key="bucket_Disinflation").input("TSLA, PANW, META, AVGO, AMZN, NVDA").run()
    assert not at.exception
    assert at.query_params.get("q1") == "TSLA,PANW,META,AVGO,AMZN,NVDA"
    at.slider[0].set_value(10).run()
    assert not at.exception
    [b for b in at.button if b.label.startswith("Reset buckets")][0].click().run()
    assert not at.exception
    assert "q1" not in at.query_params


def test_add_tickers_ranks_and_adds(offline):
    at = open_page("tab=Add tickers")
    at.text_area(key="add_text").input("NVDA, KO").run()
    [b for b in at.button if b.label == "Rank tickers"][0].click().run()
    assert not at.exception
    assert len(at.dataframe) >= 2                      # the ranking table and current buckets
    [b for b in at.button if b.label.startswith("Add ")][0].click().run()
    assert not at.exception


def test_regime_shading_one_shape_per_stretch():
    """The regime bands behind charts: one shaded band per stretch of the same regime, in
    that regime's color, added all at once."""
    from plotly.subplots import make_subplots

    import cboe_tab
    from app_settings import COLORS, REGIMES
    days = pd.bdate_range("2024-01-01", periods=7)
    winner = pd.Series([1, 1, 2, 2, 2, 1, 4], index=days, dtype=float)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    cboe_tab.shade_regimes(fig, winner, COLORS, REGIMES)
    shapes = fig.layout.shapes
    assert [s.fillcolor for s in shapes] == [COLORS[r] for r in
                                             ("Disinflation", "Reflation", "Disinflation",
                                              "Deflation")]
    assert [pd.Timestamp(s.x0) for s in shapes] == [days[0], days[2], days[5], days[6]]
    assert all(s.layer == "below" and s.opacity == 0.13 for s in shapes)
