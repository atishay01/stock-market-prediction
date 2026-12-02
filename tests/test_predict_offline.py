"""End-to-end inference on the committed model artifacts, fully offline."""
from __future__ import annotations

import math
from pathlib import Path

import pytest
from predict import (
    fetch_ticker_history,
    holdout_backtest,
    load_bundle,
    predict_next_close,
    validate_ticker,
)

CACHE = Path(__file__).resolve().parents[1] / "data" / "cache"
SNAPSHOT_TICKERS = sorted(p.stem.replace("_", "^") for p in CACHE.glob("*.csv"))


@pytest.fixture(scope="module")
def bundle():
    return load_bundle()


def test_bundle_loads_with_numpy_lstm_and_no_tensorflow(bundle) -> None:
    assert bundle.lstm_backend == "numpy"
    assert bundle.lstm_enabled
    assert len(bundle.feature_columns) == 18


@pytest.mark.parametrize("ticker", SNAPSHOT_TICKERS)
def test_every_bundled_snapshot_produces_a_sane_forecast(bundle, ticker) -> None:
    r = predict_next_close(bundle, ticker)
    for key in ("rf_prediction", "lstm_prediction", "last_close"):
        assert math.isfinite(r[key]) and r[key] > 0
    assert abs(r["rf_change_pct"]) < 10 and abs(r["lstm_change_pct"]) < 10


@pytest.mark.parametrize("headline_score", [-0.95, 0.0, 0.95])
def test_headline_sentiment_does_not_change_the_forecast(bundle, headline_score) -> None:
    base = predict_next_close(bundle, "AAPL", 0.0)
    other = predict_next_close(bundle, "AAPL", headline_score)
    assert other["rf_prediction"] == base["rf_prediction"]
    assert other["lstm_prediction"] == base["lstm_prediction"]
    assert other["headline_sentiment"] == pytest.approx(headline_score)
    assert other["sentiment_used_by_model"] is False


def test_backtest_reports_the_persistence_baseline(bundle) -> None:
    bt = holdout_backtest(bundle, "MSFT")
    assert bt["n_days"] == 120
    assert len(bt["actual"]) == len(bt["predicted"]) == len(bt["persistence"]) == 120
    assert bt["persistence_mape"] > 0 and bt["rf_mape"] > 0
    assert 0 <= bt["directional_accuracy"] <= 100


@pytest.mark.parametrize("raw,expected", [("aapl", "AAPL"), (" msft ", "MSFT"), ("^GSPC", "^GSPC"),
                                          ("BRK-B", "BRK-B"), ("BF.B", "BF.B")])
def test_validate_ticker_accepts_real_symbols(raw, expected) -> None:
    assert validate_ticker(raw) == expected


@pytest.mark.parametrize("bad", ["../sp_dataset", "../../etc/passwd", "AAPL/../x", "A B", "AAPL;rm",
                                 "", "   ", "A" * 11, "^^GSPC", "AA$L", "AAPL\x00"])
def test_validate_ticker_rejects_unsafe_input(bad) -> None:
    with pytest.raises(ValueError):
        validate_ticker(bad)


def test_path_traversal_never_reaches_the_filesystem() -> None:
    # data/sp_dataset.csv exists one level above data/cache; it must stay unreachable.
    assert (CACHE.parent / "sp_dataset.csv").exists()
    with pytest.raises(ValueError, match="Invalid ticker"):
        fetch_ticker_history("../sp_dataset")


def test_unknown_but_valid_ticker_gets_a_helpful_error() -> None:
    with pytest.raises(ValueError, match="no bundled snapshot"):
        fetch_ticker_history("ZZZZ")
