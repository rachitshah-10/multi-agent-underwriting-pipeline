import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict


class TraceEntry(BaseModel):
    """Immutable structured observability record for a single pipeline step."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    step: str
    agent: str
    input_payload: dict[str, Any]
    output_payload: dict[str, Any] | None
    duration_ms: float
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cost_usd: float
    retries: int = 0
    error: str | None = None
    queue_depth: int = 0
    timestamp: str


class TraceStore(Protocol):
    """Protocol for persisting and querying structured pipeline traces."""

    def record(self, entry: TraceEntry) -> None:
        """Append a TraceEntry to the persistent trace log."""
        ...

    def get_case_trace(self, case_id: str) -> list[TraceEntry]:
        """Retrieve all trace entries for case_id in execution order."""
        ...

    def get_all_traces(self) -> list[TraceEntry]:
        """Retrieve all trace entries across every recorded case."""
        ...


class SQLiteTraceStore:
    """SQLite (WAL) append-only trace store for multi-agent observability."""

    def __init__(self, db_path: str | Path) -> None:
        """Initialize the SQLite WAL database and create the trace_steps table."""
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Open a SQLite WAL connection, commit/rollback on exit, and close deterministically."""
        conn = sqlite3.connect(self._db_path, timeout=30.0)
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        """Create the append-only trace_steps table and case_id index."""
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS trace_steps (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    case_id TEXT NOT NULL,
                    step TEXT NOT NULL,
                    agent TEXT NOT NULL,
                    input_json TEXT NOT NULL,
                    output_json TEXT,
                    duration_ms REAL NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    total_tokens INTEGER NOT NULL,
                    cost_usd REAL NOT NULL,
                    retries INTEGER NOT NULL,
                    error TEXT,
                    queue_depth INTEGER NOT NULL,
                    timestamp TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_trace_steps_case ON trace_steps (case_id, id)"
            )

    def record(self, entry: TraceEntry) -> None:
        """Insert a new immutable trace row into trace_steps."""
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO trace_steps (
                    case_id, step, agent, input_json, output_json, duration_ms,
                    input_tokens, output_tokens, total_tokens, cost_usd,
                    retries, error, queue_depth, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.case_id,
                    entry.step,
                    entry.agent,
                    json.dumps(entry.input_payload),
                    json.dumps(entry.output_payload) if entry.output_payload is not None else None,
                    entry.duration_ms,
                    entry.input_tokens,
                    entry.output_tokens,
                    entry.total_tokens,
                    entry.cost_usd,
                    entry.retries,
                    entry.error,
                    entry.queue_depth,
                    entry.timestamp,
                ),
            )

    def get_case_trace(self, case_id: str) -> list[TraceEntry]:
        """Return ordered trace entries for a single case_id."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT case_id, step, agent, input_json, output_json, duration_ms,
                       input_tokens, output_tokens, total_tokens, cost_usd,
                       retries, error, queue_depth, timestamp
                FROM trace_steps
                WHERE case_id = ?
                ORDER BY id ASC
                """,
                (case_id,),
            ).fetchall()
            return [self._row_to_entry(row) for row in rows]

    def get_all_traces(self) -> list[TraceEntry]:
        """Return all trace entries in insertion order."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT case_id, step, agent, input_json, output_json, duration_ms,
                       input_tokens, output_tokens, total_tokens, cost_usd,
                       retries, error, queue_depth, timestamp
                FROM trace_steps
                ORDER BY id ASC
                """
            ).fetchall()
            return [self._row_to_entry(row) for row in rows]

    @staticmethod
    def _row_to_entry(row: tuple[Any, ...]) -> TraceEntry:
        """Deserialize a SQLite trace_steps row into a TraceEntry model."""
        return TraceEntry(
            case_id=str(row[0]),
            step=str(row[1]),
            agent=str(row[2]),
            input_payload=json.loads(row[3]),
            output_payload=json.loads(row[4]) if row[4] is not None else None,
            duration_ms=float(row[5]),
            input_tokens=int(row[6]),
            output_tokens=int(row[7]),
            total_tokens=int(row[8]),
            cost_usd=float(row[9]),
            retries=int(row[10]),
            error=str(row[11]) if row[11] is not None else None,
            queue_depth=int(row[12]),
            timestamp=str(row[13]),
        )
