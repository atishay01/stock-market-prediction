"""Flask dashboard: any-ticker next-day close forecasting.

Pulls OHLCV live via yfinance, engineers scale-free features, and runs the
trained cross-ticker RandomForest + LSTM to produce a next-day prediction.
"""
from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from predict import (
    holdout_backtest, load_bundle, predict_next_close, recent_series, score_headline,
    validate_ticker,
)

MAX_HEADLINE_CHARS = 300

app = Flask(__name__, template_folder=str(ROOT / "templates"), static_folder=str(ROOT / "static"))

print("Loading model artifacts ...")
BUNDLE = load_bundle()
print("Ready.")


def _clean_ticker(raw: str | None) -> str:
    """Default to AAPL when empty; otherwise validate (raises ValueError)."""
    if not raw or not raw.strip():
        return "AAPL"
    return validate_ticker(raw)


@app.route("/")
def index():
    return render_template(
        "index.html",
        metrics=BUNDLE.metrics,
        feature_count=len(BUNDLE.feature_columns),
    )


@app.get("/api/history")
def api_history():
    try:
        ticker = _clean_ticker(request.args.get("ticker"))
        return jsonify(recent_series(ticker, tail=180))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.get("/api/backtest")
def api_backtest():
    try:
        ticker = _clean_ticker(request.args.get("ticker"))
        return jsonify(holdout_backtest(BUNDLE, ticker, tail=120))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.post("/api/predict")
def api_predict():
    payload = request.get_json(silent=True) or {}
    headline = str(payload.get("headline") or "").strip()
    if len(headline) > MAX_HEADLINE_CHARS:
        return jsonify({"error": f"headline must be at most {MAX_HEADLINE_CHARS} characters"}), 400

    try:
        ticker = _clean_ticker(payload.get("ticker"))
        # VADER score is informational only; it is not a model input.
        result = predict_next_close(BUNDLE, ticker, score_headline(headline))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

    result["headline"] = headline
    return jsonify(result)


@app.get("/api/metrics")
def api_metrics():
    return jsonify(BUNDLE.metrics)


if __name__ == "__main__":
    # Local dev: bind to 127.0.0.1:5000.
    # Production (Render): gunicorn binds to $PORT via the Procfile, so this
    # branch isn't entered.
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
