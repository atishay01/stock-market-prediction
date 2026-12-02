"""Flask API behaviour (offline, using the committed artifacts)."""
from __future__ import annotations

import pytest


@pytest.fixture(scope="module")
def client():
    import app as flask_app

    flask_app.app.config["TESTING"] = True
    return flask_app.app.test_client()


def _predict(client, **payload):
    return client.post("/api/predict", json=payload)


def test_index_renders_with_a_financial_disclaimer(client) -> None:
    r = client.get("/")
    assert r.status_code == 200
    assert b"Not financial advice" in r.data


def test_predict_ok_and_headline_is_informational_only(client) -> None:
    neutral = _predict(client, ticker="AAPL", headline="").get_json()
    bullish = _predict(client, ticker="AAPL", headline="Record profits, stock soars to all-time high").get_json()
    assert neutral["rf_prediction"] == bullish["rf_prediction"]
    assert bullish["headline_sentiment"] > 0.3  # clearly positive per VADER
    assert bullish["sentiment_used_by_model"] is False
    assert "sentiment_score" not in bullish  # the old, misleading field is gone


def test_predict_ignores_a_client_supplied_sentiment_override(client) -> None:
    base = _predict(client, ticker="AAPL").get_json()
    forced = _predict(client, ticker="AAPL", sentiment_score=1.0).get_json()
    assert forced["rf_prediction"] == base["rf_prediction"]


@pytest.mark.parametrize("bad", ["../sp_dataset", "../../etc/passwd", "AAPL;DROP", "X" * 40])
def test_every_ticker_endpoint_rejects_unsafe_tickers(client, bad) -> None:
    assert _predict(client, ticker=bad).status_code == 400
    assert client.get("/api/history", query_string={"ticker": bad}).status_code == 400
    assert client.get("/api/backtest", query_string={"ticker": bad}).status_code == 400


def test_overlong_headline_is_rejected(client) -> None:
    assert _predict(client, ticker="AAPL", headline="x" * 301).status_code == 400


def test_empty_ticker_defaults_to_aapl(client) -> None:
    assert _predict(client, ticker="").get_json()["ticker"] == "AAPL"


def test_metrics_endpoint_exposes_the_baseline_and_coverage(client) -> None:
    m = client.get("/api/metrics").get_json()
    assert "persistence_baseline" in m
    assert "random_forest" in m and "lstm" in m
