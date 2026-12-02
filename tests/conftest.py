"""Shared fixtures. Makes ``src/`` and the project root importable and keeps the
suite offline: Yahoo Finance is never contacted, the bundled CSV snapshots in
``data/cache`` are used instead."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


@pytest.fixture(autouse=True)
def offline_yfinance(monkeypatch):
    """Force the snapshot fallback; fail fast and never touch the network."""
    import predict

    def _blocked(*_a, **_k):
        raise ConnectionError("network disabled in tests")

    monkeypatch.setattr(predict.yf, "download", _blocked)
    predict._HISTORY_CACHE.clear()
    yield
    predict._HISTORY_CACHE.clear()


@pytest.fixture(scope="session")
def synthetic_ohlcv() -> pd.DataFrame:
    """Deterministic 160-day random-walk OHLCV frame."""
    rng = np.random.default_rng(7)
    n = 160
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, n)))
    open_ = close * (1 + rng.normal(0, 0.004, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.004, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.004, n)))
    return pd.DataFrame(
        {
            "Date": pd.bdate_range("2024-01-01", periods=n),
            "Open": open_,
            "High": high,
            "Low": low,
            "Close": close,
            "Adj Close": close,
            "Volume": rng.integers(1_000_000, 5_000_000, n).astype(float),
        }
    )
