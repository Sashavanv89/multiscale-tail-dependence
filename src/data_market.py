"""
src/data_market.py
Downloads and caches daily adjusted close prices for SPY, HYG, TLT, and GLD
via yfinance, then computes aligned daily log returns.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

TICKERS = ["SPY", "HYG", "TLT", "GLD"]


def load_market_returns(
    tickers: list[str] = TICKERS,
    start: str = "2008-01-01",
    end: str | None = None,
    raw_dir: Path | str = "data/raw",
    proc_dir: Path | str = "data/processed",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Load cached daily log returns or pull fresh adjusted prices from Yahoo Finance."""
    raw_path = Path(raw_dir)
    proc_path = Path(proc_dir)
    raw_path.mkdir(parents=True, exist_ok=True)
    proc_path.mkdir(parents=True, exist_ok=True)

    price_file = raw_path / "market_prices.parquet"
    ret_file = proc_path / "market_returns.parquet"

    if price_file.exists() and not force_refresh:
        prices = pd.read_parquet(price_file)
        print(f"[market] Loaded cached prices: {prices.shape} from {price_file}")
    else:
        print(f"[market] Downloading {tickers} from Yahoo Finance ({start} -> {end or 'latest'})...")
        raw = yf.download(
            tickers,
            start=start,
            end=end,
            auto_adjust=True,
            progress=False,
        )
        prices = raw["Close"][tickers].dropna(how="any")
        prices.index.name = "date"
        prices.to_parquet(price_file)
        print(f"[market] Cached prices: {prices.shape} -> {price_file}")

    log_ret = np.log(prices / prices.shift(1)).dropna(how="any")
    log_ret.to_parquet(ret_file)
    print(
        f"[market] Log returns saved: {log_ret.shape[0]} days "
        f"({log_ret.index.min().date()} to {log_ret.index.max().date()})"
    )
    return log_ret


if __name__ == "__main__":
    load_market_returns()
