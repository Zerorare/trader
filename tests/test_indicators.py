import numpy as np
import pandas as pd
import pytest

from backtester.indicators import atr, bollinger, ema, macd, rsi, sma


@pytest.fixture
def prices():
    rng = np.random.default_rng(0)
    return pd.Series(
        100 + np.cumsum(rng.normal(0, 1, 200)),
        index=pd.bdate_range("2023-01-02", periods=200),
    )


def test_sma_matches_manual_mean(prices):
    result = sma(prices, 5)
    assert np.isnan(result.iloc[3])
    assert result.iloc[4] == pytest.approx(prices.iloc[:5].mean())
    assert result.iloc[-1] == pytest.approx(prices.iloc[-5:].mean())


def test_ema_converges_to_constant():
    constant = pd.Series(50.0, index=range(100))
    assert ema(constant, 10).iloc[-1] == pytest.approx(50.0)


def test_rsi_bounds_and_warmup(prices):
    result = rsi(prices, 14)
    assert result.iloc[:13].isna().all()
    valid = result.dropna()
    assert ((valid >= 0) & (valid <= 100)).all()


def test_rsi_extremes():
    rising = pd.Series(np.arange(1.0, 31.0))
    assert rsi(rising, 14).iloc[-1] == pytest.approx(100.0)
    falling = pd.Series(np.arange(31.0, 1.0, -1))
    assert rsi(falling, 14).iloc[-1] == pytest.approx(0.0, abs=1e-9)


def test_atr_positive(prices):
    df = pd.DataFrame({
        "High": prices + 1, "Low": prices - 1, "Close": prices,
    })
    result = atr(df, 14).dropna()
    assert (result > 0).all()


def test_macd_histogram_is_difference(prices):
    line, signal, hist = macd(prices)
    pd.testing.assert_series_equal(hist, line - signal)


def test_bollinger_band_ordering(prices):
    mid, upper, lower = bollinger(prices, 20)
    valid = ~mid.isna()
    assert (upper[valid] >= mid[valid]).all()
    assert (lower[valid] <= mid[valid]).all()
