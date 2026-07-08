import numpy as np
import pandas as pd
import pytest

from backtester import Backtest
from backtester.strategy import Strategy


def make_df(closes, opens=None):
    closes = np.asarray(closes, dtype=float)
    opens = closes.copy() if opens is None else np.asarray(opens, dtype=float)
    index = pd.bdate_range("2024-01-01", periods=len(closes))
    return pd.DataFrame({
        "Open": opens,
        "High": np.maximum(opens, closes) + 0.5,
        "Low": np.minimum(opens, closes) - 0.5,
        "Close": closes,
        "Volume": 1000.0,
    }, index=index)


class FixedSignals(Strategy):
    """Replays a hard-coded signal sequence for testing."""

    def __init__(self, values):
        self.values = values

    def generate_signals(self, df):
        return pd.Series(self.values, index=df.index, dtype=float)


def run(df, signal_values, **kwargs):
    kwargs.setdefault("commission_bps", 0.0)
    kwargs.setdefault("slippage_bps", 0.0)
    kwargs.setdefault("initial_cash", 100.0)
    return Backtest(df, FixedSignals(signal_values), **kwargs).run()


def test_signal_fills_at_next_open_not_same_bar():
    # Signal fires on bar 1; entry must be at bar 2's open (20), not bar 1's.
    df = make_df(closes=[10, 10, 30, 30], opens=[10, 10, 20, 30])
    result = run(df, [0, 1, 1, 1])
    trade = result.trades[0]
    assert trade.entry_time == df.index[2]
    assert trade.entry_price == pytest.approx(20.0)


def test_buy_and_hold_matches_underlying_return():
    df = make_df([100, 110, 121, 133.1])
    result = run(df, [1, 1, 1, 1])
    # Entry at bar 1's open (110); equity = 100 * (133.1 / 110).
    assert result.equity.iloc[-1] == pytest.approx(100 * 133.1 / 110)


def test_short_profits_when_price_falls():
    df = make_df([100, 100, 80, 60])
    result = run(df, [-1, -1, -1, -1])
    trade = result.trades[0]
    assert trade.direction == -1
    assert trade.pnl == pytest.approx(100 * (100 - 60) / 100)
    assert result.equity.iloc[-1] == pytest.approx(140.0)


def test_no_short_clips_to_flat():
    df = make_df([100, 100, 80, 60])
    result = run(df, [-1, -1, -1, -1], allow_short=False)
    assert result.trades == []
    assert result.equity.iloc[-1] == pytest.approx(100.0)


def test_costs_reduce_equity():
    df = make_df([100.0] * 10)
    signals = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]  # churn on a flat price
    free = run(df, signals)
    costly = run(df, signals, commission_bps=10.0, slippage_bps=10.0)
    assert free.equity.iloc[-1] == pytest.approx(100.0)
    assert costly.equity.iloc[-1] < free.equity.iloc[-1]


def test_slippage_moves_fills_against_you():
    df = make_df([100, 100, 100, 100])
    result = run(df, [1, 1, 0, 0], slippage_bps=100.0)  # 1%
    trade = result.trades[0]
    assert trade.entry_price == pytest.approx(101.0)  # buy above the open
    assert trade.exit_price == pytest.approx(99.0)  # sell below it


def test_flip_long_to_short_produces_two_trades():
    df = make_df([100, 100, 100, 100, 100])
    result = run(df, [1, 1, -1, -1, -1])
    assert len(result.trades) == 2
    first, second = result.trades
    assert (first.direction, second.direction) == (1, -1)
    assert first.exit_time == second.entry_time  # flip happens at one open


def test_open_trade_marked_closed_at_end():
    df = make_df([100, 100, 120, 140])
    result = run(df, [1, 1, 1, 1])
    trade = result.trades[0]
    assert trade.closed_at_end
    assert trade.exit_price == pytest.approx(140.0)


def test_position_sizing_fraction():
    df = make_df([100, 100, 200, 200])
    result = run(df, [1, 1, 1, 1], size=0.5)
    # Half the equity doubles: 100 -> 150.
    assert result.equity.iloc[-1] == pytest.approx(150.0)


def test_nan_signals_treated_as_flat():
    df = make_df([100, 110, 120, 130])
    result = run(df, [np.nan, np.nan, np.nan, np.nan])
    assert result.trades == []
    assert result.equity.iloc[-1] == pytest.approx(100.0)
