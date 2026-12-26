"""The model's math: votes, regimes, signals and the backtest helpers (app_calc.py)."""
import numpy as np
import pandas as pd
import pytest

import app_calc
import app_settings
import regime_model as rm
from conftest import fake_series


@pytest.fixture(scope="module")
def market():
    tickers = [t for names in rm.BUCKETS.values() for t in names]
    prices = pd.DataFrame({t: fake_series(t) for t in tickers}).loc[rm.START:]
    vix = fake_series("^VIX").loc[rm.START:]
    return prices, vix


def test_website_defaults_match_the_daily_job():
    assert app_settings.DEFAULT_BUCKETS == rm.BUCKETS
    assert app_settings.DEFAULT_START == rm.START
    assert app_settings.REGIMES == rm.REGIMES


def test_website_and_daily_job_call_the_same_regimes(market):
    """The site passes one VIX series and its own buckets; the nightly job passes a VIX
    column per stock. Both must give the same regime every day, or the site and the saved
    calls would disagree."""
    prices, vix = market
    _, _, score_job, winner_job = rm.build_regimes(prices, pd.DataFrame({t: vix for t in prices}))
    _, _, score_site, winner_site = app_calc.build_regimes(prices, vix, rm.BUCKETS,
                                                           rm.SMOOTH_DAYS)
    pd.testing.assert_frame_equal(score_job, score_site)
    pd.testing.assert_series_equal(winner_job, winner_site, check_names=False)


def test_regimes_are_one_to_four_and_scores_are_shares(market):
    prices, vix = market
    votes, raw, score, winner = app_calc.build_regimes(prices, vix, rm.BUCKETS, 19)
    assert set(votes.stack().dropna().unique()) <= {0, 1}
    assert list(score.columns) == app_settings.REGIMES
    assert score.dropna().stack().between(0, 1).all()
    assert set(winner.dropna().unique()) <= {1, 2, 3, 4}
    # after the warm-up (indicator windows + 19-day average) every day has a regime
    assert winner.iloc[:19].isna().all()
    assert winner.loc[winner.first_valid_index():].notna().all()


def test_a_stock_is_blank_before_it_traded():
    """A stock that started trading after the start date has no vote before its first price
    or during its warm-up after it, so its group's average counts only the stocks that had
    prices (it used to count it as SELL in the nightly machine-learning job)."""
    tickers = [t for names in rm.BUCKETS.values() for t in names]
    prices = pd.DataFrame({t: fake_series(t) for t in tickers}).iloc[-600:]
    prices.iloc[:200, prices.columns.get_loc("TSLA")] = np.nan       # TSLA "lists" on day 200
    vix = fake_series("^VIX").reindex(prices.index)
    vote = rm.stock_vote(prices["TSLA"], vix)
    assert vote.iloc[:200 + rm.WARMUP_DAYS].isna().all()
    assert vote.iloc[200 + rm.WARMUP_DAYS:].notna().all()
    votes, raw, _, _ = rm.build_regimes(prices, vix)
    others = [t for t in rm.BUCKETS["Disinflation"] if t != "TSLA"]
    early = prices.index[100]
    assert raw.loc[early, "Disinflation"] == pytest.approx(votes.loc[early, others].mean())


def test_ties_go_to_the_first_regime():
    """Same rule as the spreadsheet's IF chain: on a tie the earlier quad wins."""
    flat = pd.DataFrame(100.0, index=pd.bdate_range("2024-01-01", periods=80),
                        columns=[t for names in rm.BUCKETS.values() for t in names])
    vix = pd.Series(15.0, index=flat.index)
    _, _, _, winner = app_calc.build_regimes(flat, vix, rm.BUCKETS, 19)
    assert (winner.dropna() == 1).all()


def test_rsi_stays_between_0_and_100():
    close = fake_series("RSI")
    r = rm.rsi(close, 14).dropna()
    assert len(r) and r.between(0, 100).all()
    rising = pd.Series(np.arange(1.0, 101.0))
    assert rm.rsi(rising, 14).dropna().iloc[-1] == pytest.approx(100)


def test_lag_verdict_wording():
    corr = pd.Series({-5: 0.1, 0: 0.2, 5: 0.6})
    assert app_calc.lag_verdict(corr) == (5, "Leads by ~5 days")
    corr = pd.Series({-9: 0.5, 0: 0.2, 5: 0.1})
    assert app_calc.lag_verdict(corr) == (-9, "Lags by ~9 days")
    assert app_calc.lag_verdict(pd.Series({0: 0.05, 3: 0.02}))[1] == "No clear link"


def test_lead_lag_finds_a_known_delay():
    """A signal that copies the asset's 20-day return from 7 days ago lags by about 7 days."""
    asset = fake_series("QQQ").iloc[-2000:]
    past = asset / asset.shift(20) - 1
    signal = past.shift(7)
    best, verdict = app_calc.lag_verdict(app_calc.lead_lag(signal, asset))
    assert best == -7, verdict


def test_signal_kinds():
    px = pd.DataFrame({t: fake_series(t) for t in ("HYG", "IEF", "^VIX", "^VIX3M", "^TNX", "^IRX")})
    for name, spec in app_settings.SIGNALS.items():
        if not set(spec["tickers"]) <= set(px):
            continue
        out = app_calc.compute_signal(spec, px, 65)
        assert out is not None, name
        assert {"level", "warning", "risk_on"} <= set(out.columns), name
        assert set(out["warning"].dropna().unique()) <= {0, 1}, name


def test_trade_delay_means_no_peeking():
    """A position decided at one close earns the return from the next day on."""
    idx = pd.bdate_range("2024-01-01", periods=5)
    pos = pd.Series([0, 1, 1, 0, 0], index=idx, dtype=float)
    asset = pd.Series([0.0, 0.10, 0.20, 0.30, 0.40], index=idx)
    cash = pd.Series(0.0, index=idx)
    got = app_calc.hold(pos, asset, cash, delay=1, cost=0)
    assert np.isnan(got.iloc[0])                      # nothing known before the first close
    assert list(got.iloc[1:].round(10)) == [0.0, 0.20, 0.30, 0.0]
    with_cost = app_calc.hold(pos, asset, cash, delay=1, cost=0.01)
    assert with_cost.iloc[2] == pytest.approx(0.20 - 0.01)     # buying costs 1%


def test_sharpe_of_steady_gains_is_high_and_flat_has_none():
    idx = pd.bdate_range("2020-01-01", periods=500)
    cash = pd.Series(0.0, index=idx)
    noisy_up = pd.Series(0.001 + np.random.default_rng(1).normal(0, 0.002, 500), index=idx)
    assert app_calc.sharpe_of(noisy_up, cash) > 3
    assert np.isnan(app_calc.sharpe_of(pd.Series(0.0, index=idx), cash))
