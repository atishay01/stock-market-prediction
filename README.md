# Any-Ticker Next-Day Close Forecast

[![CI](https://github.com/atishay01/stock-market-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/atishay01/stock-market-prediction/actions/workflows/ci.yml)

A cross-ticker next-day forecasting project: scale-free engineered features, a
**Random Forest** and a **Keras LSTM** trained on one pooled dataset, and a small
**Flask** dashboard that accepts any ticker.

> **Not financial advice.** This is an educational project. As the results below
> show, the models are **barely distinguishable from "tomorrow = today"**. Do not
> trade on it.

## Results (read this first)

Held-out test set: 13 tickers, 4,524 rows, 2024-11-22 to 2026-04-16 (time split,
trained on 2019-05-17 to 2024-11-21). Source of truth: `models/metrics.json`
(a test fails if this table and that file disagree).

| Model | MAPE (close) | Lift vs. naive baseline | Directional accuracy | R² on returns |
|---|---|---|---|---|
| Naive baseline ("tomorrow = today") | 1.341% | n/a | n/a (it never predicts a direction) | -0.0017 |
| Random Forest | 1.336% | **+0.37%** | 52.98% | 0.0079 |
| LSTM | 1.376% | **-2.61%** (worse) | 52.58% | -0.0885 |

What this means, plainly:

- **The Random Forest beats the naive baseline by 0.37%**, which is a rounding
  error in MAPE terms. **The LSTM is worse than the baseline.**
- **R² on returns is about zero** for both, so the models explain essentially none
  of the variance in next-day returns. The high R² on *price* (0.998) is just the
  price level carrying over from yesterday; any model that copies today's close
  scores the same.
- Directional accuracy of ~53% is only slightly above a coin flip. Test rows from
  different tickers on the same day are correlated, so a naive binomial test would
  overstate how significant that is.
- The RF fits its training data far better than the test data (R² on returns 0.1751
  train vs 0.0079 test), i.e. it overfits.
- No transaction costs, slippage or walk-forward re-training are modelled.
  There is one 80/20 time split, not a rolling evaluation.

Efficient-market intuition says these numbers are exactly what to expect from
daily OHLCV features alone. The value of this repo is the engineering and the
honest evaluation, not the forecasts.

## What the "sentiment" column really is

The model input named `sentiment_score` is **not news sentiment**. It is the
previous day's return, clipped to +/-5% and scaled to [-1, 1]
(`features.sentiment_proxy`). The name is a leftover: the saved models, scaler
and `feature_columns.json` all expect it, and renaming it requires retraining.

An earlier version of the dashboard let a typed headline override this column at
inference time. That fed the models a number they were never trained on (and
zeros for every earlier bar), so the headline moved the forecast by an amount that
meant nothing. This is fixed:

- Training and inference share a single implementation, and a regression test
  (`tests/test_features.py`) asserts the two produce identical features.
- The optional headline is scored with VADER and **shown for context only**; it
  does not change the forecast. The API returns `sentiment_used_by_model: false`.

Real news sentiment would need a dated headline dataset and retraining; that is
listed under *Next steps*.

## Training-data coverage

`src/train.py` requests 15 tickers. **The committed model was trained on 13**:
`^GSPC` and `AAPL` are absent from `models/metrics.json`, which means their
downloads failed during that run and were skipped silently. The training script
now records `requested_tickers`, `skipped_tickers` and `coverage_pct` in
`metrics.json`, prints a warning banner, and accepts `--strict` to fail instead.
The committed `metrics.json` pre-dates this and will pick the fields up on the
next training run. It also has an empty `per_ticker_rf_metrics`, which the current
`train.py` does populate, so the committed artifacts were produced by an older
version of the script: **re-running `python src/train.py --strict` and committing
the result is the first item under *Next steps*.**

## Architecture

```
yfinance (curl_cffi Chrome impersonation)   -> falls back to data/cache/*.csv snapshots
        |  15 requested tickers x 7 years
        v
src/features.py  -- 18 scale-free features (one implementation, used by training AND inference)
        |
        +-- src/train.py   -- RandomForestRegressor + 2-layer Keras LSTM; writes models/
        |
        +-- src/predict.py -- ticker validation, 5-min cached fetch, features, forecast
                 |
                 v
          app.py (Flask)  -- /, /api/predict, /api/history, /api/backtest, /api/metrics
```

Features: 1/5/10-day returns, volume ratios, high-low and open-close spreads,
MA(5/10/20) ratios, 10-day volatility, momentum, five lagged close returns, and the
lagged-return proxy described above. Every feature is a ratio, so one model covers
`^GSPC` (~thousands) and NVDA (~hundreds).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt                       # includes TensorFlow for training
python src/train.py            # optional: retrain (add --strict to fail on missing tickers)
python app.py                  # http://127.0.0.1:5000
```

The repo ships trained artifacts, so `python app.py` works without retraining. The
production requirements (`requirements-prod.txt`) exclude TensorFlow: the LSTM is
served by a pure-numpy forward pass (`src/lstm_numpy.py`) from `models/lstm_weights.npz`.

## API

| Method | Route | Purpose |
|---|---|---|
| GET | `/` | Dashboard |
| GET | `/api/history?ticker=X` | Last ~180 closes |
| GET | `/api/backtest?ticker=X` | Predicted vs actual next-day close (last ~120 days) with the naive baseline |
| GET | `/api/metrics` | Contents of `models/metrics.json` |
| POST | `/api/predict` | `{ticker, headline?}` returns RF and LSTM next-close; headline sentiment is informational |

Tickers are validated against `^?[A-Z0-9]{1,6}([.-][A-Z0-9]{1,3})?` before they
reach Yahoo Finance or the filesystem. (Earlier, the raw string was used to build a
file path for the snapshot fallback, which is a path-traversal pattern; it is now
covered by tests.) Headlines are limited to 300 characters.

## Tests

```bash
pip install -r requirements-prod.txt pytest
pytest                      # 58 tests, fully offline (Yahoo Finance is never contacted)
```

They cover feature correctness and the train/inference parity guarantee, causality
(no look-ahead), scale-freeness, ticker validation, end-to-end forecasts on the
committed artifacts for every bundled snapshot, the Flask API, and a check that this
README's results table matches `models/metrics.json`. CI runs them on every push.

## Deployment notes (Render)

Render's free tier (512 MB RAM) cannot fit TensorFlow, so production uses the numpy
LSTM. Yahoo Finance blocks data-centre IPs, so the deployed server falls back to the
bundled CSV snapshots in `data/cache/` (refresh with `python src/snapshot_data.py`).
Set `LOAD_LSTM=false` to serve the Random Forest only. Start command: see `Procfile`.

## Repository layout

```
.
├── app.py                  Flask entry point
├── src/
│   ├── features.py         scale-free features (shared by training and inference)
│   ├── train.py            multi-ticker downloader + RF + LSTM trainer
│   ├── predict.py          validation, data fetch, inference
│   ├── data_quality.py     training-ticker coverage bookkeeping
│   ├── lstm_numpy.py       TensorFlow-free LSTM forward pass
│   ├── export_lstm_weights.py   Keras -> .npz exporter
│   └── snapshot_data.py    refresh data/cache/*.csv
├── models/                 trained artifacts + metrics.json
├── data/cache/             2-year OHLCV snapshots (offline / production fallback)
├── tests/                  pytest suite
├── templates/, static/     dashboard
└── notebooks/stock_analysis.ipynb
```

## Next steps

- Re-run `python src/train.py --strict` and commit the new artifacts so the models,
  `metrics.json` and the script agree (see *Training-data coverage*).
- Retrain with a dated news-headline dataset so sentiment is a real input, and compare
  against this baseline.
- Walk-forward (rolling) evaluation with a significance test that accounts for
  cross-ticker correlation.
- Try targets with a better signal-to-noise ratio (e.g. volatility) where daily
  features are known to carry information.

## License

MIT (see `LICENSE`).
