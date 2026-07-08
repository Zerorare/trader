"""The backtest engine.

Execution model (deliberately conservative):
- A signal computed at bar t's close is filled at bar t+1's OPEN.
- Slippage moves the fill against you: buys fill above the open, sells below.
- Commission is charged on every fill as basis points of traded notional.
- Position size is a fraction of current equity (default: fully invested).
- Only direction changes trigger trades (+1/0/-1 targets); fractional shares
  are allowed, margin interest and borrow fees are not modeled.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from backtester.metrics import compute_metrics
from backtester.strategy import Strategy


@dataclass
class Trade:
    direction: int  # +1 long, -1 short
    entry_time: pd.Timestamp
    entry_price: float
    shares: float
    exit_time: pd.Timestamp | None = None
    exit_price: float | None = None
    pnl: float = 0.0  # net of commissions on both fills
    return_pct: float = 0.0  # pnl / entry notional
    bars_held: int = 0
    closed_at_end: bool = False  # still open when data ran out


@dataclass
class BacktestResult:
    equity: pd.Series
    trades: list[Trade]
    metrics: dict = field(default_factory=dict)
    strategy_name: str = ""

    def summary(self) -> str:
        lines = [f"Strategy: {self.strategy_name}"]
        for key, value in self.metrics.items():
            lines.append(f"  {key:<20} {value}")
        return "\n".join(lines)

    def trades_frame(self) -> pd.DataFrame:
        return pd.DataFrame([vars(t) for t in self.trades])


class Backtest:
    def __init__(
        self,
        df: pd.DataFrame,
        strategy: Strategy,
        initial_cash: float = 100_000.0,
        commission_bps: float = 1.0,
        slippage_bps: float = 2.0,
        size: float = 1.0,
        allow_short: bool = True,
        periods_per_year: int = 252,
    ):
        if not 0 < size <= 1.0:
            raise ValueError("size must be in (0, 1] — leverage is not modeled")
        self.df = df
        self.strategy = strategy
        self.initial_cash = initial_cash
        self.commission = commission_bps / 10_000.0
        self.slippage = slippage_bps / 10_000.0
        self.size = size
        self.allow_short = allow_short
        self.periods_per_year = periods_per_year

    def _fill_price(self, open_price: float, side: int) -> float:
        """side=+1 buy (pay up), side=-1 sell (receive less)."""
        return open_price * (1 + side * self.slippage)

    def run(self) -> BacktestResult:
        df = self.df
        signals = self.strategy.generate_signals(df)
        target = (
            signals.reindex(df.index)
            .astype(float)
            .clip(-1, 1)
            .fillna(0.0)
            .shift(1)  # decision at close of t executes at open of t+1
            .fillna(0.0)
        )
        if not self.allow_short:
            target = target.clip(lower=0.0)
        # Only direction matters; trade on sign changes.
        target_dir = np.sign(target).astype(int)

        opens = df["Open"].to_numpy()
        closes = df["Close"].to_numpy()
        index = df.index

        cash = self.initial_cash
        shares = 0.0
        current: Trade | None = None
        trades: list[Trade] = []
        equity = np.empty(len(df))

        for i in range(len(df)):
            want = int(target_dir.iloc[i])
            have = 0 if shares == 0 else (1 if shares > 0 else -1)

            if want != have:
                open_price = opens[i]
                # Close the existing position at the open.
                if current is not None:
                    side = -have  # sell to close long, buy to cover short
                    fill = self._fill_price(open_price, side)
                    notional = abs(shares) * fill
                    fee = notional * self.commission
                    cash += shares * fill - fee  # negative shares -> buyback cost
                    current.exit_time = index[i]
                    current.exit_price = fill
                    current.bars_held = i - index.get_loc(current.entry_time)
                    entry_notional = abs(current.shares) * current.entry_price
                    entry_fee = entry_notional * self.commission
                    gross = current.shares * (fill - current.entry_price)
                    current.pnl = gross - fee - entry_fee
                    current.return_pct = current.pnl / entry_notional
                    trades.append(current)
                    current = None
                    shares = 0.0
                # Open the new position at the same open.
                if want != 0:
                    fill = self._fill_price(open_price, want)
                    equity_now = cash  # flat at this point
                    qty = (equity_now * self.size) / fill
                    if qty > 0:
                        shares = want * qty
                        fee = qty * fill * self.commission
                        cash -= shares * fill + fee  # short: adds proceeds
                        current = Trade(
                            direction=want,
                            entry_time=index[i],
                            entry_price=fill,
                            shares=shares,
                        )

            equity[i] = cash + shares * closes[i]

        # Mark the final open trade closed at the last close for trade stats.
        if current is not None:
            last_price = closes[-1]
            entry_notional = abs(current.shares) * current.entry_price
            entry_fee = entry_notional * self.commission
            current.exit_time = index[-1]
            current.exit_price = last_price
            current.bars_held = len(df) - 1 - index.get_loc(current.entry_time)
            current.pnl = current.shares * (last_price - current.entry_price) - entry_fee
            current.return_pct = current.pnl / entry_notional
            current.closed_at_end = True
            trades.append(current)

        equity_series = pd.Series(equity, index=index, name="equity")
        metrics = compute_metrics(
            equity_series, trades, self.initial_cash, self.periods_per_year
        )
        return BacktestResult(
            equity=equity_series,
            trades=trades,
            metrics=metrics,
            strategy_name=str(self.strategy),
        )
