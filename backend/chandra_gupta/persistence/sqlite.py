"""SQLite connection, checkpointer, and thread/document metadata helpers."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver

from chandra_gupta.core.config import settings


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_sqlite_connection(db_path: Path | None = None) -> sqlite3.Connection:
    """Open a thread-safe SQLite connection for Streamlit dev mode."""
    target = Path(db_path) if db_path is not None else settings.db_path
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_metadata_tables(conn: sqlite3.Connection) -> None:
    """Create app-owned metadata tables if they do not already exist."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS threads (
            thread_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            thread_id TEXT NOT NULL,
            source_name TEXT NOT NULL,
            source_type TEXT NOT NULL,
            item_count INTEGER NOT NULL,
            chunk_count INTEGER NOT NULL,
            store_dir TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        """
    )
    conn.commit()


def create_checkpointer(conn: sqlite3.Connection) -> SqliteSaver:
    """Initialize LangGraph's SqliteSaver checkpointer and ensure its schema."""
    checkpointer = SqliteSaver(conn)
    checkpointer.setup()
    return checkpointer


def upsert_thread(
    conn: sqlite3.Connection,
    thread_id: str,
    title: str | None = None,
) -> None:
    """Insert a thread row or bump `updated_at` (updating title only if given)."""
    now = _utc_now_iso()
    tid = str(thread_id)
    row = conn.execute(
        "SELECT title FROM threads WHERE thread_id = ?",
        (tid,),
    ).fetchone()

    if row is None:
        conn.execute(
            """
            INSERT INTO threads (thread_id, title, created_at, updated_at)
            VALUES (?, ?, ?, ?)
            """,
            (tid, title or "New chat", now, now),
        )
    elif title is not None:
        conn.execute(
            "UPDATE threads SET title = ?, updated_at = ? WHERE thread_id = ?",
            (title, now, tid),
        )
    else:
        conn.execute(
            "UPDATE threads SET updated_at = ? WHERE thread_id = ?",
            (now, tid),
        )
    conn.commit()


def list_threads(conn: sqlite3.Connection) -> list[dict[str, str]]:
    """Return all saved threads ordered most-recently-updated first."""
    rows = conn.execute(
        """
        SELECT thread_id, title, created_at, updated_at
        FROM threads
        ORDER BY updated_at DESC
        """
    ).fetchall()
    return [dict(row) for row in rows]


def save_document_record(
    conn: sqlite3.Connection,
    *,
    thread_id: str,
    source_name: str,
    source_type: str,
    item_count: int,
    chunk_count: int,
    store_dir: str,
) -> None:
    """Record an ingested knowledge source linked to `thread_id`."""
    conn.execute(
        """
        INSERT INTO documents (
            thread_id, source_name, source_type, item_count, chunk_count, store_dir, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            str(thread_id),
            source_name,
            source_type,
            int(item_count),
            int(chunk_count),
            store_dir,
            _utc_now_iso(),
        ),
    )
    conn.commit()


def list_thread_documents(
    conn: sqlite3.Connection,
    thread_id: str,
) -> list[dict[str, Any]]:
    """Return indexed knowledge sources for `thread_id` ordered newest first."""
    rows = conn.execute(
        """
        SELECT id, thread_id, source_name, source_type, item_count, chunk_count, store_dir, created_at
        FROM documents
        WHERE thread_id = ?
        ORDER BY id DESC
        """,
        (str(thread_id),),
    ).fetchall()
    return [dict(row) for row in rows]


def delete_thread(
    conn: sqlite3.Connection,
    checkpointer: SqliteSaver,
    thread_id: str,
) -> None:
    """Delete a thread's metadata, document rows, and all LangGraph checkpoints."""
    tid = str(thread_id)
    conn.execute("DELETE FROM documents WHERE thread_id = ?", (tid,))
    conn.execute("DELETE FROM threads WHERE thread_id = ?", (tid,))
    conn.commit()

    if hasattr(checkpointer, "delete_thread"):
        checkpointer.delete_thread(tid)
    else:
        for table in ("checkpoints", "checkpoint_writes"):
            conn.execute(f"DELETE FROM {table} WHERE thread_id = ?", (tid,))
        conn.commit()
