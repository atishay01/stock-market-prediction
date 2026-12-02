"""Training-data coverage bookkeeping (kept free of TensorFlow so it is testable)."""
from __future__ import annotations


def ticker_coverage(requested: list[str], downloaded: list[str]) -> dict:
    """Which of the requested tickers actually made it into the training set.

    ``train.py`` used to skip tickers that failed to download without leaving a
    trace, so a published model could silently be trained on fewer tickers than
    its documentation claimed.
    """
    got = set(downloaded)
    skipped = [t for t in requested if t not in got]
    return {
        "requested_tickers": list(requested),
        "skipped_tickers": skipped,
        "coverage_pct": round(100.0 * (len(requested) - len(skipped)) / len(requested), 1)
        if requested
        else 0.0,
    }
