# trader

A small, honest backtesting engine for daily OHLCV data. Code a trading idea
as rules, run it against history with realistic costs, and find out whether it
has an edge **before** risking money on it.

## Why "honest"?

Most homemade backtests are accidentally optimistic. This engine is built to
avoid the classic traps:

- **No lookahead.** A signal computed on bar *t*'s close is filled at bar
  *t+1*'s **open**. You can never trade on information you wouldn't have had.
- **Costs are always on.** Commission and slippage (in basis points) are
  charged on every fill, and slippage always moves the price *against* you.
- **A benchmark is always shown.** Every run prints buy-and-hold on the same
  data with the same costs — the bar your strategy has to clear.

## Quick start

```bash
pip install -r requirements.txt

# Run the demo on bundled synthetic data (works offline)
python run_backtest.py --strategy sma_crossover --demo

# Run on your own data (any CSV with Date/Open/High/Low/Close columns —
# broker exports, Yahoo Finance downloads, and Stooq files all work)
python run_backtest.py --strategy rsi_reversion --csv data/SPY.csv

# Download data directly (requires internet)
python run_backtest.py --strategy sma_crossover --symbol SPY --start 2015-01-01

# Tune strategy parameters and trading costs
python run_backtest.py --strategy sma_crossover --demo \
    -p fast=10 -p slow=100 --commission-bps 2 --slippage-bps 5 --no-short

# Save the equity curve and trade list for further analysis
python run_backtest.py --strategy rsi_reversion --demo \
    --equity-out results/equity.csv --trades-out results/trades.csv
```

Run the tests with `python -m pytest tests/`.

## What a run reports

Final equity, total return, CAGR, annualized volatility, Sharpe, Sortino,
max drawdown, market exposure, trade count, win rate, average win/loss,
profit factor, and expectancy per trade — followed by the buy-and-hold
benchmark on identical data and costs.

## Writing your own strategy

Create a file in `strategies/`, subclass `Strategy`, and return a Series of
target positions (+1 long, −1 short, 0 flat) using only past data:

```python
import pandas as pd
from backtester.indicators import ema
from backtester.strategy import Strategy

class EmaTrend(Strategy):
    name = "EmaTrend"

    def __init__(self, span: int = 50):
        self.span = span

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        trend = ema(df["Close"], self.span)
        return (df["Close"] > trend).astype(float)  # long above trend, flat below
```

Then register it in `strategies/__init__.py` and run it from the CLI. The
engine handles the signal-to-fill delay for you — just never use future rows
(no negative `shift`, no centered rolling windows).

Included indicators: SMA, EMA, RSI, ATR, MACD, Bollinger bands
(`backtester/indicators.py`). Included strategies: `buy_and_hold`,
`sma_crossover`, `rsi_reversion`.

## Repository layout

```
backtester/       engine, data loading, indicators, metrics, strategy base
strategies/       strategy implementations + registry
tests/            pytest suite (engine accounting, indicators, metrics)
data/             sample_demo.csv (synthetic); your real data stays untracked
run_backtest.py   command-line runner
```

## Honest limitations

- Daily bars, one instrument per run, no leverage, no margin/borrow costs.
- Fills at the open with linear slippage — real fills can be worse in fast
  markets or thin books.
- The bundled sample data is **synthetic**. A strategy that wins on it proves
  the plumbing works, nothing more. Use real data for real conclusions.
- A good backtest is evidence, not a guarantee. Beware of overfitting: the
  more parameter combinations you try, the less the best one means. Keep some
  data unseen for out-of-sample validation before trusting any result.
