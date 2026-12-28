"""The statistical checks (validation.py), on cases whose answers are known."""
import math

import numpy as np
import pandas as pd
import pytest

import validation as v

DAYS = pd.bdate_range("2010-01-01", periods=3000)


def noise(seed, mean=0.0005, sd=0.01, n=3000):
    return pd.Series(np.random.default_rng(seed).normal(mean, sd, n), index=DAYS[:n])


def test_known_formulas():
    assert v.expected_max_normal(1) == 0
    assert v.expected_max_normal(2) == pytest.approx(1 / math.sqrt(math.pi), abs=1e-4)
    assert v.expected_max_normal(16) == pytest.approx(1.766, abs=0.002)
    assert v.binomial_tail(1, 1) == pytest.approx(0.25)
    assert v.binomial_tail(0, 7) == pytest.approx(1)
    assert v.binomial_tail(5, 10) == pytest.approx(0.0781, abs=1e-4)
    assert [v.calls_needed(n) for n in (5, 10, 20, 40)] == [4, 6, 9, 16]


def test_same_strategy_twice_has_no_gap():
    a = noise(1)
    r = v.compare(a, a, n_boot=300)
    assert r["sharpe_gap"] == 0 and r["sharpe_gap_range"] == (0.0, 0.0)
    assert r["share_higher_sharpe"] == 0 and r["share_smaller_drop"] == 0


def test_point_numbers_match_the_backtest_formulas():
    import lab
    a, cash = noise(2), pd.Series(0.0001, index=DAYS)
    r = v.compare(a, a, cash, n_boot=100)["a"]
    s = lab.stats(a, cash)
    assert r["sharpe"] == pytest.approx(s["Sharpe"])
    assert r["worst_drop"] == pytest.approx(s["Worst drop"])
    assert r["per_year"] == pytest.approx(s["Per year"], rel=1e-3)


def test_the_95_range_covers_the_true_sharpe_about_95_percent_of_the_time():
    true = 0.0005 / 0.01 * math.sqrt(252)
    hits = sum(lo <= true <= hi for lo, hi in
               (v.compare(noise(100 + s, n=1500), noise(100 + s, n=1500), n_boot=400,
                          seed=s)["a"]["sharpe_range"] for s in range(60)))
    assert 0.85 <= hits / 60 <= 1.0


def test_a_clearly_better_strategy_wins_almost_every_history():
    a = noise(3)
    r = v.compare(a + 0.0004, a, n_boot=500)
    assert r["share_higher_sharpe"] > 0.99 and r["sharpe_gap_range"][0] > 0


def test_drawdown_episodes():
    days = pd.bdate_range("2020-01-01", periods=8)
    ret = pd.Series([0.0, -0.1, -0.1, 0.25, 0.0, -0.2, 0.3, 0.01], index=days)
    eps = v.drawdowns(ret)
    assert [e["depth"] for e in eps] == pytest.approx([-0.20, -0.19])
    assert eps[1] == {"peak": "2020-01-01", "bottom": "2020-01-03", "recovered": "2020-01-06",
                      "depth": pytest.approx(-0.19)}
    still_down = v.drawdowns(pd.Series([0.0, -0.3, 0.1], index=days[:3]))
    assert still_down[0]["recovered"] is None


def test_luck_bar_grows_with_setups_tried():
    assert v.luck_bar(1, 0.07) == 0
    assert v.luck_bar(15, 0.07) == pytest.approx(0.07 * v.expected_max_normal(15))
    assert v.luck_bar(15, 0.07) > v.luck_bar(3, 0.07)
