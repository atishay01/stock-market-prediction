"""Feature-engineering invariants.

``test_training_and_inference_features_are_identical`` is the regression test
for the train/serve skew: inference used to feed a VADER score (and zeros for
every earlier row) into a column the models were trained on as a lagged return.
"""
from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
from features import (
    FEATURE_COLUMNS,
    build_features,
    build_inference_features,
    sentiment_proxy,
)


def test_training_and_inference_features_are_identical(synthetic_ohlcv) -> None:
    train = build_features(synthetic_ohlcv).set_index("Date")
    infer = build_inference_features(synthetic_ohlcv).set_index("Date")
    common = train.index.intersection(infer.index)
    assert len(common) > 100
    pd.testing.assert_frame_equal(
        train.loc[common, FEATURE_COLUMNS], infer.loc[common, FEATURE_COLUMNS]
    )


def test_inference_keeps_the_latest_bar_that_training_must_drop(synthetic_ohlcv) -> None:
    train = build_features(synthetic_ohlcv)
    infer = build_inference_features(synthetic_ohlcv)
    assert infer["Date"].iloc[-1] == synthetic_ohlcv["Date"].iloc[-1]
    assert train["Date"].iloc[-1] < infer["Date"].iloc[-1]  # no target for the last day


def test_inference_builder_takes_no_sentiment_input() -> None:
    assert list(inspect.signature(build_inference_features).parameters) == ["df"]


def test_no_lookahead_features_do_not_change_when_the_future_is_removed(synthetic_ohlcv) -> None:
    cut = 120
    full = build_inference_features(synthetic_ohlcv).set_index("Date")
    part = build_inference_features(synthetic_ohlcv.iloc[:cut]).set_index("Date")
    pd.testing.assert_frame_equal(
        full.loc[part.index, FEATURE_COLUMNS], part[FEATURE_COLUMNS], check_exact=False
    )


def test_target_is_next_day_return(synthetic_ohlcv) -> None:
    train = build_features(synthetic_ohlcv).set_index("Date")
    close = synthetic_ohlcv.set_index("Date")["Close"]
    expected = (close.shift(-1) / close - 1).loc[train.index]
    np.testing.assert_allclose(train["target_return"], expected, rtol=1e-12)


def test_sentiment_column_is_a_lagged_return_proxy_not_news(synthetic_ohlcv) -> None:
    close = synthetic_ohlcv["Close"]
    proxy = sentiment_proxy(close)
    expected = (close.pct_change().shift(1).clip(-0.05, 0.05) / 0.05).fillna(0.0)
    np.testing.assert_allclose(proxy, expected)
    assert proxy.between(-1, 1).all()
    # uses only information from before the current bar
    assert proxy.iloc[0] == 0.0 and proxy.iloc[1] == 0.0


def test_features_are_scale_free(synthetic_ohlcv) -> None:
    """Multiplying every price by 1000 must not change any feature."""
    scaled = synthetic_ohlcv.copy()
    for col in ("Open", "High", "Low", "Close", "Adj Close"):
        scaled[col] = scaled[col] * 1000
    a = build_inference_features(synthetic_ohlcv)[FEATURE_COLUMNS]
    b = build_inference_features(scaled)[FEATURE_COLUMNS]
    np.testing.assert_allclose(a.values, b.values, rtol=1e-9, atol=1e-12)
