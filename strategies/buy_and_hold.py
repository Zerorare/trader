"""Always long. The benchmark every active strategy has to beat."""

import pandas as pd

from backtester.strategy import Strategy


class BuyAndHold(Strategy):
    name = "BuyAndHold"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        return pd.Series(1.0, index=df.index)
