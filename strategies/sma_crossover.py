"""Classic trend-following: long when the fast SMA is above the slow SMA.

With allow_short, goes short when fast is below slow; otherwise sits flat.
"""

import numpy as np
import pandas as pd

from backtester.indicators import sma
from backtester.strategy import Strategy


class SmaCrossover(Strategy):
    name = "SmaCrossover"

    def __init__(self, fast: int = 20, slow: int = 50):
        if fast >= slow:
            raise ValueError("fast window must be smaller than slow window")
        self.fast = fast
        self.slow = slow

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        fast_ma = sma(df["Close"], self.fast)
        slow_ma = sma(df["Close"], self.slow)
        signal = pd.Series(np.sign(fast_ma - slow_ma), index=df.index)
        return signal.fillna(0.0)
