#!/usr/bin/env python3
"""Run a backtest from the command line.

Examples:
    # Synthetic demo data (works offline):
    python run_backtest.py --strategy sma_crossover --demo

    # Your own CSV (any export with Date/Open/High/Low/Close columns):
    python run_backtest.py --strategy rsi_reversion --csv data/SPY.csv

    # Live download (requires internet + `pip install yfinance`):
    python run_backtest.py --strategy sma_crossover --symbol SPY --start 2015-01-01

    # Tune parameters:
    python run_backtest.py --strategy sma_crossover --demo -p fast=10 -p slow=100
"""

from __future__ import annotations

import argparse
import sys

from backtester import Backtest
from backtester.data import fetch_yfinance, load_csv, synthetic
from strategies import REGISTRY


def parse_params(pairs: list[str]) -> dict:
    params = {}
    for pair in pairs:
        if "=" not in pair:
            raise SystemExit(f"Bad -p value {pair!r}; expected name=value")
        key, value = pair.split("=", 1)
        try:
            params[key] = int(value)
        except ValueError:
            try:
                params[key] = float(value)
            except ValueError:
                params[key] = value
    return params


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--strategy", required=True, choices=sorted(REGISTRY))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--csv", help="path to an OHLCV CSV file")
    source.add_argument("--symbol", help="ticker to download via yfinance")
    source.add_argument("--demo", action="store_true", help="use synthetic demo data")
    parser.add_argument("--start", default=None, help="start date for --symbol (YYYY-MM-DD)")
    parser.add_argument("--end", default=None, help="end date for --symbol (YYYY-MM-DD)")
    parser.add_argument("-p", "--param", action="append", default=[], metavar="NAME=VALUE",
                        help="strategy parameter, repeatable (e.g. -p fast=10 -p slow=50)")
    parser.add_argument("--cash", type=float, default=100_000.0)
    parser.add_argument("--commission-bps", type=float, default=1.0)
    parser.add_argument("--slippage-bps", type=float, default=2.0)
    parser.add_argument("--size", type=float, default=1.0,
                        help="fraction of equity per position, 0 < size <= 1")
    parser.add_argument("--no-short", action="store_true", help="long-only")
    parser.add_argument("--equity-out", help="write the equity curve to this CSV path")
    parser.add_argument("--trades-out", help="write the trade list to this CSV path")
    args = parser.parse_args(argv)

    if args.csv:
        df = load_csv(args.csv)
    elif args.symbol:
        df = fetch_yfinance(args.symbol, start=args.start, end=args.end)
    else:
        df = synthetic()

    strategy = REGISTRY[args.strategy](**parse_params(args.param))
    result = Backtest(
        df,
        strategy,
        initial_cash=args.cash,
        commission_bps=args.commission_bps,
        slippage_bps=args.slippage_bps,
        size=args.size,
        allow_short=not args.no_short,
    ).run()

    print(f"Data: {len(df)} bars, {df.index[0].date()} to {df.index[-1].date()}")
    print(result.summary())

    # Same data, same costs, no timing — the bar to clear.
    if args.strategy != "buy_and_hold":
        benchmark = Backtest(
            df, REGISTRY["buy_and_hold"](), initial_cash=args.cash,
            commission_bps=args.commission_bps, slippage_bps=args.slippage_bps,
        ).run()
        print(f"\nBenchmark (buy & hold): total_return "
              f"{benchmark.metrics['total_return']}, max_drawdown "
              f"{benchmark.metrics['max_drawdown']}, sharpe {benchmark.metrics['sharpe']}")

    if args.equity_out:
        result.equity.to_csv(args.equity_out)
        print(f"Equity curve written to {args.equity_out}")
    if args.trades_out:
        result.trades_frame().to_csv(args.trades_out, index=False)
        print(f"Trades written to {args.trades_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
