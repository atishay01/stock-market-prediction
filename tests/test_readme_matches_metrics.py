"""The README results table must be derived from models/metrics.json.

The README once advertised MAPEs (1.29% / 1.30%) that the saved metrics did not
support, and omitted that the LSTM was worse than the naive baseline. This
keeps documentation and artifacts honest.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
M = json.loads((ROOT / "models" / "metrics.json").read_text())


def _has(*needles: str) -> None:
    for n in needles:
        assert n in README, f"README is missing {n!r}; update it from models/metrics.json"


def test_mape_and_baseline_match() -> None:
    _has(
        f"{M['persistence_baseline']['metrics']['mape']:.3f}%",
        f"{M['random_forest']['metrics']['mape']:.3f}%",
        f"{M['lstm']['metrics']['mape']:.3f}%",
    )


def test_lift_vs_baseline_is_disclosed_with_sign() -> None:
    rf, lstm = M["random_forest"]["lift_vs_persistence_pct"], M["lstm"]["lift_vs_persistence_pct"]
    _has(f"+{rf:.2f}%", f"-{abs(lstm):.2f}%")
    assert lstm < 0, "if the LSTM now beats the baseline, rewrite the README prose"


def test_directional_accuracy_and_r2_match() -> None:
    _has(
        f"{M['random_forest']['metrics']['directional_accuracy']:.2f}%",
        f"{M['lstm']['metrics']['directional_accuracy']:.2f}%",
        f"{M['random_forest']['metrics']['r2_returns']:.4f}",
        f"{M['lstm']['metrics']['r2_returns']:.4f}",
        f"{M['random_forest']['train_metrics']['r2_returns']:.4f}",
        f"{M['persistence_baseline']['metrics']['r2_returns']:.4f}",
    )


def test_dataset_description_matches() -> None:
    _has(
        f"{M['n_test_rows']:,}",
        M["test_date_range"][0],
        M["test_date_range"][1],
        M["train_date_range"][0],
        f"{len(M['train_tickers'])} tickers",
    )


def test_ticker_gap_is_disclosed() -> None:
    import ast

    tree = ast.parse((ROOT / "src" / "train.py").read_text(encoding="utf-8"))
    requested: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "TRAIN_TICKERS":
            requested = ast.literal_eval(node.value)
    skipped = [t for t in requested if t not in M["train_tickers"]]
    # Whatever the committed model is missing must be named in the README.
    for t in skipped:
        assert f"`{t}`" in README, f"README must disclose that {t} is missing from training"
    if "requested_tickers" in M:
        assert M["skipped_tickers"] == skipped
