import numpy as np
import pandas as pd
import pytest

from backtester.data import load_csv, synthetic
from backtester.engine import Trade
from backtester.metrics import compute_metrics, max_drawdown


def test_max_drawdown_known_series():
    equity = pd.Series([100, 120, 90, 110, 80, 130])
    # Worst decline: 120 -> 80 = -33.33%.
    assert max_drawdown(equity) == pytest.approx(-1 / 3)


def test_max_drawdown_monotonic_rise_is_zero():
    equity = pd.Series([100, 101, 102, 103])
    assert max_drawdown(equity) == pytest.approx(0.0)


def make_trade(pnl, notional=100.0):
    t = Trade(direction=1, entry_time=pd.Timestamp("2024-01-01"),
              entry_price=100.0, shares=notional / 100.0)
    t.exit_time = pd.Timestamp("2024-01-05")
    t.exit_price = 100.0 + pnl / t.shares
    t.pnl = pnl
    t.return_pct = pnl / notional
    t.bars_held = 4
    return t


def test_trade_stats():
    equity = pd.Series(
        np.linspace(100, 120, 50), index=pd.bdate_range("2024-01-01", periods=50)
    )
    trades = [make_trade(10), make_trade(20), make_trade(-15)]
    metrics = compute_metrics(equity, trades, initial_cash=100.0)
    assert metrics["num_trades"] == 3
    assert metrics["win_rate"] == "66.67%"
    assert metrics["avg_win"] == "15.00"
    assert metrics["avg_loss"] == "-15.00"
    assert metrics["profit_factor"] == "2.00"


def test_synthetic_data_is_valid_ohlcv():
    df = synthetic(n_days=500)
    assert len(df) == 500
    assert (df["High"] >= df[["Open", "Close"]].max(axis=1)).all()
    assert (df["Low"] <= df[["Open", "Close"]].min(axis=1)).all()
    assert (df["Close"] > 0).all()
    assert df.index.is_monotonic_increasing


def test_load_csv_handles_lowercase_and_adj_close(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text(
        "date,open,high,low,adj close,volume\n"
        "2024-01-02,10,11,9,10.5,1000\n"
        "2024-01-03,10.5,12,10,11.5,1100\n"
    )
    df = load_csv(str(path))
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert df["Close"].iloc[0] == 10.5
    assert isinstance(df.index, pd.DatetimeIndex)
