from data_quality import ticker_coverage


def test_full_coverage() -> None:
    c = ticker_coverage(["A", "B"], ["B", "A"])
    assert c["skipped_tickers"] == [] and c["coverage_pct"] == 100.0


def test_skipped_tickers_are_reported_in_request_order() -> None:
    c = ticker_coverage(["^GSPC", "AAPL", "MSFT", "KO"], ["MSFT", "KO"])
    assert c["skipped_tickers"] == ["^GSPC", "AAPL"]
    assert c["coverage_pct"] == 50.0
    assert c["requested_tickers"] == ["^GSPC", "AAPL", "MSFT", "KO"]


def test_empty_request_does_not_divide_by_zero() -> None:
    assert ticker_coverage([], [])["coverage_pct"] == 0.0
