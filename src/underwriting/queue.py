import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class QueuedMessage:
    """Immutable message row stored in the persistent SQLite message-passing queue."""

    message_id: int
    topic: str
    case_id: str
    payload_json: str
    created_at: str
    consumed: bool


class MessageQueue(Protocol):
    """Protocol for a persistent explicit message-passing queue between pipeline stages."""

    def enqueue(self, topic: str, case_id: str, payload_json: str) -> int:
        """Append a new immutable message to topic and return its message ID."""
        ...

    def dequeue(self, topic: str, case_id: str | None = None) -> QueuedMessage | None:
        """Claim the oldest unconsumed message on topic without modifying its payload."""
        ...

    def depth(self, topic: str) -> int:
        """Return count of unconsumed messages currently queued on topic."""
        ...

    def all_messages(self, case_id: str) -> list[QueuedMessage]:
        """Return all immutable messages recorded for case_id in insertion order."""
        ...


class SQLiteMessageQueue:
    """SQLite (WAL) append-only message-passing queue with immutable message payloads."""

    def __init__(self, db_path: str | Path) -> None:
        """Initialize the SQLite WAL database and create the message_queue table."""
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
        """Create the immutable message_queue table and topic lookup index."""
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS message_queue (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    topic TEXT NOT NULL,
                    case_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    consumed INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_message_queue_topic_consumed
                ON message_queue (topic, consumed, id)
                """
            )

    def enqueue(self, topic: str, case_id: str, payload_json: str) -> int:
        """Insert a new immutable message row into topic and return its row ID."""
        created_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO message_queue (topic, case_id, payload_json, created_at, consumed)
                VALUES (?, ?, ?, ?, 0)
                """,
                (topic, case_id, payload_json, created_at),
            )
            return int(cursor.lastrowid or 0)

    def dequeue(self, topic: str, case_id: str | None = None) -> QueuedMessage | None:
        """Atomically claim the next unconsumed message; never modifies payload_json."""
        with self._lock, self._connect() as conn:
            if case_id is not None:
                row = conn.execute(
                    """
                    SELECT id, topic, case_id, payload_json, created_at
                    FROM message_queue
                    WHERE topic = ? AND case_id = ? AND consumed = 0
                    ORDER BY id ASC
                    LIMIT 1
                    """,
                    (topic, case_id),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT id, topic, case_id, payload_json, created_at
                    FROM message_queue
                    WHERE topic = ? AND consumed = 0
                    ORDER BY id ASC
                    LIMIT 1
                    """,
                    (topic,),
                ).fetchone()

            if row is None:
                return None

            # Only delivery status changes; payload_json remains strictly immutable
            conn.execute("UPDATE message_queue SET consumed = 1 WHERE id = ?", (row[0],))
            return QueuedMessage(
                message_id=int(row[0]),
                topic=str(row[1]),
                case_id=str(row[2]),
                payload_json=str(row[3]),
                created_at=str(row[4]),
                consumed=True,
            )

    def depth(self, topic: str) -> int:
        """Return the number of unconsumed messages currently waiting on topic."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM message_queue WHERE topic = ? AND consumed = 0",
                (topic,),
            ).fetchone()
            return int(row[0]) if row else 0

    def all_messages(self, case_id: str) -> list[QueuedMessage]:
        """Return every immutable queued message ever recorded for case_id."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, topic, case_id, payload_json, created_at, consumed
                FROM message_queue
                WHERE case_id = ?
                ORDER BY id ASC
                """,
                (case_id,),
            ).fetchall()
            return [
                QueuedMessage(
                    message_id=int(r[0]),
                    topic=str(r[1]),
                    case_id=str(r[2]),
                    payload_json=str(r[3]),
                    created_at=str(r[4]),
                    consumed=bool(r[5]),
                )
                for r in rows
            ]
