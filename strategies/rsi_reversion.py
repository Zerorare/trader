"""Mean reversion: buy oversold (RSI below the lower bound), exit when RSI
recovers past the neutral level. Long-only by design — shorting overbought
conditions historically bleeds in uptrending markets.
"""

import pandas as pd

from backtester.indicators import rsi
from backtester.strategy import Strategy


class RsiReversion(Strategy):
    name = "RsiReversion"

    def __init__(self, window: int = 14, lower: float = 30.0, exit_level: float = 55.0):
        if not lower < exit_level:
            raise ValueError("exit_level must be above lower")
        self.window = window
        self.lower = lower
        self.exit_level = exit_level

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        r = rsi(df["Close"], self.window)
        signal = pd.Series(index=df.index, dtype=float)
        signal[r < self.lower] = 1.0
        signal[r > self.exit_level] = 0.0
        # Hold the position between entry and exit triggers.
        return signal.ffill().fillna(0.0)
