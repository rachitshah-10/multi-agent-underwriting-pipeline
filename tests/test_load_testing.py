import asyncio

import pytest

from underwriting.load_test import LoadTestConfig, percentile, run_async_load_test

# ---------- LoadTestConfig validation ----------


def test_load_test_config_rejects_zero_total_requests():
    with pytest.raises(ValueError):
        LoadTestConfig(total_requests=0, concurrency=4)


def test_load_test_config_rejects_zero_concurrency():
    with pytest.raises(ValueError):
        LoadTestConfig(total_requests=10, concurrency=0)


def test_load_test_config_rejects_negative_simulated_latency():
    with pytest.raises(ValueError):
        LoadTestConfig(total_requests=10, concurrency=4, simulated_latency_ms=-0.5)


# ---------- percentile ----------


def test_percentile_empty_list_returns_zero():
    assert percentile([], 95.0) == pytest.approx(0.0)


def test_percentile_median_of_sorted_values_returns_middle_value():
    assert percentile([10.0, 20.0, 30.0, 40.0, 50.0], 50.0) == pytest.approx(30.0)


def test_percentile_p99_of_sorted_values_returns_top_value():
    assert percentile([1.0, 2.0, 3.0, 4.0, 100.0], 99.0) == pytest.approx(100.0)


# ---------- run_async_load_test ----------


def test_run_async_load_test_completes_all_concurrent_requests(tmp_path):
    config = LoadTestConfig(total_requests=30, concurrency=10, simulated_latency_ms=0.0)

    report = asyncio.run(run_async_load_test(config, db_dir=tmp_path))

    assert report.succeeded == 30


def test_run_async_load_test_produces_zero_cross_applicant_context_bleed(tmp_path):
    config = LoadTestConfig(total_requests=30, concurrency=10, simulated_latency_ms=0.0)

    report = asyncio.run(run_async_load_test(config, db_dir=tmp_path))

    assert report.context_bleed_count == 0


def test_run_async_load_test_balances_all_three_decision_outcomes(tmp_path):
    config = LoadTestConfig(total_requests=30, concurrency=10, simulated_latency_ms=0.0)

    report = asyncio.run(run_async_load_test(config, db_dir=tmp_path))

    assert report.decision_counts == {"APPROVE": 10, "DENY": 10, "REFER_TO_UNDERWRITER": 10}


def test_run_async_load_test_reports_positive_throughput_rps(tmp_path):
    config = LoadTestConfig(total_requests=15, concurrency=5, simulated_latency_ms=0.0)

    report = asyncio.run(run_async_load_test(config, db_dir=tmp_path))

    assert report.throughput_rps > 0.0
