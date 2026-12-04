import sqlite3
from contextlib import closing

import pytest

from underwriting.queue import SQLiteMessageQueue
from underwriting.tracing import SQLiteTraceStore, TraceEntry

SAMPLE_TRACE = TraceEntry(
    case_id="APP-TRACE-001",
    step="intake",
    agent="intake_agent",
    input_payload={"case_id": "APP-TRACE-001"},
    output_payload={"intended_use": "commute"},
    duration_ms=420.5,
    input_tokens=120,
    output_tokens=45,
    total_tokens=165,
    cost_usd=0.001035,
    retries=0,
    error=None,
    queue_depth=1,
    timestamp="2026-12-03T17:00:00Z",
)


# ---------- SQLiteMessageQueue ----------


def test_sqlite_message_queue_enables_wal_journal_mode(tmp_path):
    db_path = tmp_path / "queue.db"
    SQLiteMessageQueue(db_path)

    with closing(sqlite3.connect(db_path)) as conn:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]

    assert mode.lower() == "wal"


def test_sqlite_message_queue_enqueue_increases_topic_depth(tmp_path):
    queue = SQLiteMessageQueue(tmp_path / "queue.db")

    queue.enqueue("intake_done", "CASE-1", '{"ok": true}')

    assert queue.depth("intake_done") == 1


def test_sqlite_message_queue_dequeue_returns_enqueued_payload_fifo(tmp_path):
    queue = SQLiteMessageQueue(tmp_path / "queue.db")
    queue.enqueue("intake_done", "CASE-1", '{"seq": 1}')
    queue.enqueue("intake_done", "CASE-2", '{"seq": 2}')

    msg = queue.dequeue("intake_done")

    assert getattr(msg, "payload_json", None) == '{"seq": 1}'


def test_sqlite_message_queue_dequeue_decrements_unconsumed_depth(tmp_path):
    queue = SQLiteMessageQueue(tmp_path / "queue.db")
    queue.enqueue("intake_done", "CASE-1", '{"seq": 1}')

    queue.dequeue("intake_done")

    assert queue.depth("intake_done") == 0


def test_sqlite_message_queue_dequeue_empty_topic_returns_none(tmp_path):
    queue = SQLiteMessageQueue(tmp_path / "queue.db")

    msg = queue.dequeue("intake_done")

    assert msg is None


def test_sqlite_message_queue_dequeue_by_case_id_returns_matching_case_only(tmp_path):
    queue = SQLiteMessageQueue(tmp_path / "queue.db")
    queue.enqueue("intake_done", "CASE-A", '{"owner": "A"}')
    queue.enqueue("intake_done", "CASE-B", '{"owner": "B"}')

    msg = queue.dequeue("intake_done", case_id="CASE-B")

    assert getattr(msg, "payload_json", None) == '{"owner": "B"}'


def test_sqlite_message_queue_preserves_immutable_row_after_dequeue(tmp_path):
    queue = SQLiteMessageQueue(tmp_path / "queue.db")
    queue.enqueue("intake_done", "CASE-1", '{"immutable": 1}')
    queue.dequeue("intake_done", case_id="CASE-1")

    history = queue.all_messages("CASE-1")

    assert [m.payload_json for m in history] == ['{"immutable": 1}']


def test_sqlite_message_queue_exposes_no_payload_mutation_method(tmp_path):
    queue = SQLiteMessageQueue(tmp_path / "queue.db")

    assert not hasattr(queue, "update_payload")


# ---------- SQLiteTraceStore ----------


def test_sqlite_trace_store_enables_wal_journal_mode(tmp_path):
    db_path = tmp_path / "traces.db"
    SQLiteTraceStore(db_path)

    with closing(sqlite3.connect(db_path)) as conn:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]

    assert mode.lower() == "wal"


def test_sqlite_trace_store_persists_and_retrieves_trace_step(tmp_path):
    store = SQLiteTraceStore(tmp_path / "traces.db")

    store.record(SAMPLE_TRACE)

    assert store.get_case_trace("APP-TRACE-001")[0].agent == "intake_agent"


def test_sqlite_trace_store_preserves_token_counts_and_cost(tmp_path):
    store = SQLiteTraceStore(tmp_path / "traces.db")

    store.record(SAMPLE_TRACE)

    assert store.get_case_trace("APP-TRACE-001")[0].cost_usd == pytest.approx(0.001035)


def test_sqlite_trace_store_isolates_traces_by_case_id(tmp_path):
    store = SQLiteTraceStore(tmp_path / "traces.db")
    store.record(SAMPLE_TRACE)
    store.record(SAMPLE_TRACE.model_copy(update={"case_id": "APP-TRACE-002"}))

    assert len(store.get_case_trace("APP-TRACE-001")) == 1


def test_sqlite_trace_store_get_all_traces_returns_entries_across_cases(tmp_path):
    store = SQLiteTraceStore(tmp_path / "traces.db")
    store.record(SAMPLE_TRACE)
    store.record(SAMPLE_TRACE.model_copy(update={"case_id": "APP-TRACE-002"}))

    assert [e.case_id for e in store.get_all_traces()] == ["APP-TRACE-001", "APP-TRACE-002"]
