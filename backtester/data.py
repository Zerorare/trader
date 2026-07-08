"""Data loading: CSV files, optional yfinance download, and synthetic data."""

from __future__ import annotations

import numpy as np
import pandas as pd

OHLCV = ["Open", "High", "Low", "Close", "Volume"]

# Common CSV header spellings mapped to our canonical names.
_COLUMN_ALIASES = {
    "open": "Open",
    "high": "High",
    "low": "Low",
    "close": "Close",
    "adj close": "Close",
    "adj_close": "Close",
    "adjclose": "Close",
    "volume": "Volume",
    "vol": "Volume",
    "date": "Date",
    "time": "Date",
    "datetime": "Date",
    "timestamp": "Date",
}


def _standardize(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names, set a DatetimeIndex, sort, and validate."""
    renames = {}
    for col in df.columns:
        key = str(col).strip().lower()
        if key in _COLUMN_ALIASES:
            target = _COLUMN_ALIASES[key]
            # Prefer 'Close' over 'Adj Close' if both exist; first mapping wins.
            if target not in renames.values():
                renames[col] = target
    df = df.rename(columns=renames)

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.set_index("Date")
    elif not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("CSV needs a Date/Datetime column or a datetime index")

    missing = [c for c in ("Open", "High", "Low", "Close") if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")
    if "Volume" not in df.columns:
        df["Volume"] = 0.0

    df = df[OHLCV].astype(float).sort_index()
    df = df[~df.index.duplicated(keep="first")].dropna()
    if len(df) == 0:
        raise ValueError("No usable rows after cleaning")
    return df


def load_csv(path: str) -> pd.DataFrame:
    """Load an OHLCV CSV (broker/Yahoo/Stooq export formats all work)."""
    return _standardize(pd.read_csv(path))


def fetch_yfinance(symbol: str, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """Download daily bars from Yahoo Finance (requires internet + yfinance)."""
    import yfinance as yf

    raw = yf.download(symbol, start=start, end=end, progress=False, auto_adjust=True)
    if raw is None or len(raw) == 0:
        raise RuntimeError(f"No data returned for {symbol!r} (network blocked or bad symbol?)")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    return _standardize(raw.reset_index())


def synthetic(
    n_days: int = 2520,
    start: str = "2016-01-04",
    seed: int = 4,
    initial_price: float = 100.0,
) -> pd.DataFrame:
    """Generate synthetic daily OHLCV data with drifting/mean-reverting regimes.

    Useful for demos and tests when no real data is available. Not a market —
    a strategy that wins here proves the plumbing works, nothing more.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, periods=n_days)

    # Alternate regimes: trend up, chop, trend down, chop...
    log_returns = np.empty(n_days)
    i = 0
    regime = 0
    while i < n_days:
        length = int(rng.integers(60, 180))
        length = min(length, n_days - i)
        drift = (0.0009, 0.0001, -0.0006, 0.0002)[regime % 4]
        vol = (0.010, 0.014, 0.018, 0.012)[regime % 4]
        log_returns[i : i + length] = rng.normal(drift, vol, length)
        i += length
        regime += 1

    close = initial_price * np.exp(np.cumsum(log_returns))
    prev_close = np.concatenate(([initial_price], close[:-1]))
    gap = rng.normal(0, 0.003, n_days)
    open_ = prev_close * np.exp(gap)
    intraday = np.abs(rng.normal(0, 0.008, n_days))
    high = np.maximum(open_, close) * (1 + intraday)
    low = np.minimum(open_, close) * (1 - intraday)
    volume = rng.integers(1_000_000, 5_000_000, n_days).astype(float)

    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=pd.DatetimeIndex(dates, name="Date"),
    )
