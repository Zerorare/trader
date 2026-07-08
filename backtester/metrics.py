"""Performance metrics computed from an equity curve and a trade list."""

from __future__ import annotations

import numpy as np
import pandas as pd


def max_drawdown(equity: pd.Series) -> float:
    """Largest peak-to-trough decline, as a negative fraction (e.g. -0.23)."""
    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0
    return float(drawdown.min())


def compute_metrics(
    equity: pd.Series,
    trades: list,
    initial_cash: float,
    periods_per_year: int = 252,
) -> dict:
    returns = equity.pct_change().dropna()
    n_periods = len(equity)
    final = float(equity.iloc[-1])

    total_return = final / initial_cash - 1.0
    years = n_periods / periods_per_year
    cagr = (final / initial_cash) ** (1 / years) - 1.0 if years > 0 and final > 0 else float("nan")

    vol = float(returns.std(ddof=0) * np.sqrt(periods_per_year)) if len(returns) else float("nan")
    sharpe = (
        float(returns.mean() / returns.std(ddof=0) * np.sqrt(periods_per_year))
        if len(returns) and returns.std(ddof=0) > 0
        else float("nan")
    )
    downside = returns[returns < 0]
    sortino = (
        float(returns.mean() / downside.std(ddof=0) * np.sqrt(periods_per_year))
        if len(downside) and downside.std(ddof=0) > 0
        else float("nan")
    )
    mdd = max_drawdown(equity)

    closed = [t for t in trades if t.exit_time is not None]
    wins = [t for t in closed if t.pnl > 0]
    losses = [t for t in closed if t.pnl <= 0]
    win_rate = len(wins) / len(closed) if closed else float("nan")
    avg_win = float(np.mean([t.pnl for t in wins])) if wins else 0.0
    avg_loss = float(np.mean([t.pnl for t in losses])) if losses else 0.0
    gross_profit = sum(t.pnl for t in wins)
    gross_loss = -sum(t.pnl for t in losses)
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")
    # Expected pnl per trade as a % of entry notional.
    expectancy = float(np.mean([t.return_pct for t in closed])) if closed else float("nan")
    bars_in_market = sum(t.bars_held for t in closed)
    exposure = bars_in_market / n_periods if n_periods else float("nan")

    def pct(x: float) -> str:
        return f"{x * 100:.2f}%" if np.isfinite(x) else "n/a"

    def num(x: float) -> str:
        return f"{x:.2f}" if np.isfinite(x) else "n/a"

    return {
        "final_equity": f"{final:,.2f}",
        "total_return": pct(total_return),
        "cagr": pct(cagr),
        "volatility_ann": pct(vol),
        "sharpe": num(sharpe),
        "sortino": num(sortino),
        "max_drawdown": pct(mdd),
        "exposure": pct(exposure),
        "num_trades": len(closed),
        "win_rate": pct(win_rate),
        "avg_win": f"{avg_win:,.2f}",
        "avg_loss": f"{avg_loss:,.2f}",
        "profit_factor": num(profit_factor) if np.isfinite(profit_factor) else "inf",
        "expectancy_per_trade": pct(expectancy),
    }
