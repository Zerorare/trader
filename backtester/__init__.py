"""A small, honest backtesting engine for daily OHLCV data.

Design principles:
- No lookahead: a signal computed on bar t's close is executed at bar t+1's open.
- Costs are always modeled: commission and slippage in basis points.
- Strategies are pure functions of history: DataFrame in, target position out.
"""

from backtester.engine import Backtest, BacktestResult
from backtester.strategy import Strategy

__all__ = ["Backtest", "BacktestResult", "Strategy"]
