"""Strategy interface.

A strategy maps an OHLCV DataFrame to a Series of *target positions*:
    +1 = long, -1 = short, 0 = flat
computed using only information available at each bar's close. The engine
shifts signals by one bar and fills at the next open, so strategies never
need to worry about lookahead themselves — just don't peek forward
(no negative shift, no centered rolling windows, no using future rows).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class Strategy(ABC):
    """Subclass and implement generate_signals(). Parameters go in __init__."""

    #: Human-readable name used in reports; defaults to the class name.
    name: str = ""

    def __str__(self) -> str:
        params = ", ".join(f"{k}={v}" for k, v in sorted(vars(self).items()))
        return f"{self.name or type(self).__name__}({params})"

    @abstractmethod
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """Return target position per bar: +1 long, -1 short, 0 flat.

        Values are clipped to [-1, 1] by the engine; NaN is treated as 0.
        """
        raise NotImplementedError
