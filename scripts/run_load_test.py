"""Run the async concurrency & load-testing benchmark against SQLite WAL queues."""

import argparse
import asyncio
import shutil
import sys
from pathlib import Path

from underwriting.load_test import LoadTestConfig, run_async_load_test


def main() -> None:
    """Parse CLI args, execute the load test, and print throughput and isolation metrics."""
    parser = argparse.ArgumentParser(description="Async underwriting load-test harness")
    parser.add_argument("--requests", type=int, default=500, help="Total checkout requests")
    parser.add_argument("--concurrency", type=int, default=50, help="Max concurrent workers")
    parser.add_argument(
        "--latency-ms",
        type=float,
        default=0.0,
        help="Simulated per-LLM-call latency in milliseconds",
    )
    args = parser.parse_args()

    db_dir = Path("traces/load_test")
    if db_dir.exists():
        shutil.rmtree(db_dir)

    config = LoadTestConfig(
        total_requests=args.requests,
        concurrency=args.concurrency,
        simulated_latency_ms=args.latency_ms,
    )
    report = asyncio.run(run_async_load_test(config, db_dir=db_dir))

    bleed_pct = (report.context_bleed_count / report.total_requests) * 100.0
    print("=== ASYNC CONCURRENCY & LOAD-TEST BENCHMARK (SQLite WAL QUEUE) ===")
    print(
        f"  Requests:            {report.succeeded}/{report.total_requests} succeeded "
        f"({report.failed} failed)"
    )
    print(f"  Concurrency:         {config.concurrency} workers")
    print(f"  Wall Time:           {report.total_wall_ms:.1f} ms")
    print(f"  Throughput:          {report.throughput_rps:.1f} req/sec")
    print(
        f"  Latency p50/p95/p99: {report.p50_ms:.1f} ms / "
        f"{report.p95_ms:.1f} ms / {report.p99_ms:.1f} ms"
    )
    print(f"  Peak Queue Depth:    {report.max_queue_depth} unconsumed messages")
    print(
        f"  Context Bleed:       {report.context_bleed_count} / "
        f"{report.total_requests} ({bleed_pct:.2f}%)"
    )
    print(f"  Decisions:           {report.decision_counts}")


if __name__ == "__main__":
    sys.exit(main())
