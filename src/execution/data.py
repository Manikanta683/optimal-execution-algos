"""Optional real-data loader (yfinance). The library works fully on
synthetic data; this module only adds real closes when the network
reaches Yahoo Finance. Callers must label which source was used.
"""

from __future__ import annotations

import numpy as np


def load_real_closes(symbol: str, period: str = "6mo", interval: str = "1d") -> tuple[np.ndarray, str]:
    """Download closes for ``symbol``; returns (prices, source).

    Raises RuntimeError if yfinance is missing or the download fails
    or returns no data, so callers can fall back to synthetic GBM and
    say so explicitly.
    """
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("yfinance is not installed") from exc
    try:
        data = yf.download(symbol, period=period, interval=interval, progress=False, auto_adjust=True)
    except Exception as exc:  # pragma: no cover - network dependent
        raise RuntimeError(f"yfinance download failed for {symbol}: {exc}") from exc
    if data is None or len(data) == 0:
        raise RuntimeError(f"yfinance returned no data for {symbol}")
    closes = np.asarray(data["Close"].to_numpy(dtype=float)).ravel()
    closes = closes[np.isfinite(closes)]
    if len(closes) < 5:
        raise RuntimeError(f"yfinance returned too few closes for {symbol}")
    return closes, "yahoo-finance"
