"""Unified PostgreSQL checkpointer, metadata tables, and Long-Term Memory (Stage 12).

Implements the three core long-term memory flows:
1. Memory Retrieval (Read-Only Personalisation Flow)
2. Memory Creation & Structured Extraction (Write Flow)
3. Deduplication Strategy (`is_new` Flag + normalized text guard)
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.store.base import BaseStore
from pydantic import BaseModel, Field

from chandra_gupta.core.state import ChatState


# ----------------------------- Pydantic Schemas ------------------------------
class MemoryItem(BaseModel):
    text: str = Field(
        description="Atomic, durable fact or preference about the user."
    )
    is_new: bool = Field(
        description=(
            "True ONLY if this fact is genuinely new and NOT already stated, "
            "paraphrased, or implied by existing memories."
        )
    )


class MemoryDecision(BaseModel):
    should_write: bool = Field(
        description="True if any durable user-specific memory should be saved."
    )
    memories: list[MemoryItem] = Field(default_factory=list)


# ----------------------------- Pure Helpers ----------------------------------
def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def memory_namespace(user_id: str) -> tuple[str, str, str]:
    """Return the isolated per-user memory namespace tuple."""
    uid = str(user_id).strip() or "default-user"
    return ("user", uid, "memories")


def normalize_memory_text(text: str) -> str:
    """Normalize memory text for case- and whitespace-insensitive deduplication."""
    return " ".join((text or "").lower().split())


def filter_new_memories(
    decision: MemoryDecision,
    existing_texts: Sequence[str],
) -> list[str]:
    """Two-layer deduplication: LLM `is_new` flag + normalized string guard."""
    if not decision.should_write:
        return []

    seen = {normalize_memory_text(t) for t in existing_texts if t}
    accepted: list[str] = []
    for item in decision.memories:
        if not item.is_new:
            continue
        clean = " ".join((item.text or "").split())
        if not clean:
            continue
        norm = normalize_memory_text(clean)
        if norm in seen:
            continue
        seen.add(norm)
        accepted.append(clean)
    return accepted


def format_memories_for_prompt(memories: Sequence[str]) -> str:
    """Format stored user memories as a compact read-only system prompt block."""
    clean = [m.strip() for m in memories if m and m.strip()]
    if not clean:
        return ""
    bullets = "\n".join(f"- {m}" for m in clean)
    return (
        "Known facts and preferences about this user (from long-term memory; "
        "personalize naturally without mentioning internal memory storage):\n"
        f"{bullets}"
    )


# ----------------------------- Pooled Postgres Setup -------------------------
def create_postgres_pool(postgres_uri: str):
    """Create a ConnectionPool configured for LangGraph Saver & Store DDL."""
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool

    pool = ConnectionPool(
        conninfo=postgres_uri,
        max_size=10,
        open=True,
        kwargs={
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
        },
    )
    return pool


def create_postgres_checkpointer(pool):
    """Initialize LangGraph's PostgresSaver checkpointer and schema."""
    from langgraph.checkpoint.postgres import PostgresSaver

    saver = PostgresSaver(pool)
    saver.setup()
    return saver


def create_postgres_store(pool):
    """Initialize LangGraph's PostgresStore and schema."""
    from langgraph.store.postgres import PostgresStore

    store = PostgresStore(pool)
    store.setup()
    return store


def init_postgres_metadata_tables(pool) -> None:
    """Create app-owned `threads` and `documents` tables in PostgreSQL."""
    with pool.connection() as conn:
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
                id SERIAL PRIMARY KEY,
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


def pg_upsert_thread(pool, thread_id: str, title: str | None = None) -> None:
    now = _utc_now_iso()
    tid = str(thread_id)
    with pool.connection() as conn:
        row = conn.execute(
            "SELECT title FROM threads WHERE thread_id = %s",
            (tid,),
        ).fetchone()
        if row is None:
            conn.execute(
                """
                INSERT INTO threads (thread_id, title, created_at, updated_at)
                VALUES (%s, %s, %s, %s)
                """,
                (tid, title or "New chat", now, now),
            )
        elif title is not None:
            conn.execute(
                "UPDATE threads SET title = %s, updated_at = %s WHERE thread_id = %s",
                (title, now, tid),
            )
        else:
            conn.execute(
                "UPDATE threads SET updated_at = %s WHERE thread_id = %s",
                (now, tid),
            )


def pg_list_threads(pool) -> list[dict[str, str]]:
    with pool.connection() as conn:
        rows = conn.execute(
            """
            SELECT thread_id, title, created_at, updated_at
            FROM threads
            ORDER BY updated_at DESC
            """
        ).fetchall()
    return [dict(r) for r in rows]


def pg_save_document_record(
    pool,
    *,
    thread_id: str,
    source_name: str,
    source_type: str,
    item_count: int,
    chunk_count: int,
    store_dir: str,
) -> None:
    with pool.connection() as conn:
        conn.execute(
            """
            INSERT INTO documents (
                thread_id, source_name, source_type, item_count, chunk_count, store_dir, created_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s)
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


def pg_list_thread_documents(pool, thread_id: str) -> list[dict[str, Any]]:
    with pool.connection() as conn:
        rows = conn.execute(
            """
            SELECT id, thread_id, source_name, source_type, item_count, chunk_count, store_dir, created_at
            FROM documents
            WHERE thread_id = %s
            ORDER BY id DESC
            """,
            (str(thread_id),),
        ).fetchall()
    return [dict(r) for r in rows]


def pg_delete_thread(pool, checkpointer, thread_id: str) -> None:
    tid = str(thread_id)
    with pool.connection() as conn:
        conn.execute("DELETE FROM documents WHERE thread_id = %s", (tid,))
        conn.execute("DELETE FROM threads WHERE thread_id = %s", (tid,))
    if hasattr(checkpointer, "delete_thread"):
        checkpointer.delete_thread(tid)


# ----------------------------- Flow 1: Retrieval -----------------------------
def retrieve_user_memories(
    store: BaseStore | None,
    user_id: str,
    query: str = "",
    limit: int = 12,
) -> list[str]:
    """Read-only personalization flow: fetch stored facts for `user_id`."""
    if store is None:
        return []
    ns = memory_namespace(user_id)
    items = store.search(ns, query=query or None, limit=limit)
    results: list[str] = []
    for item in items:
        data = item.value.get("data") if isinstance(item.value, dict) else None
        if isinstance(data, str) and data.strip():
            results.append(data.strip())
    return results


def list_user_memories(
    store: BaseStore | None,
    user_id: str,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Return structured memory entries for UI inspection."""
    if store is None:
        return []
    ns = memory_namespace(user_id)
    items = store.search(ns, limit=limit)
    entries: list[dict[str, Any]] = []
    for item in items:
        val = item.value if isinstance(item.value, dict) else {}
        text = str(val.get("data", "")).strip()
        if text:
            entries.append(
                {
                    "id": item.key,
                    "text": text,
                    "created_at": str(val.get("created_at", "")),
                }
            )
    return entries


def delete_user_memory(
    store: BaseStore | None,
    user_id: str,
    memory_id: str,
) -> None:
    """Remove a single memory item for `user_id`."""
    if store is None:
        return
    store.delete(memory_namespace(user_id), str(memory_id))


# ----------------------------- Flow 2 & 3: Write + is_new Dedup --------------
def _latest_human_text(messages: Sequence[Any]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            content = msg.content
            if isinstance(content, str):
                return content.strip()
            if isinstance(content, list):
                return " ".join(
                    item.get("text", "") if isinstance(item, dict) else str(item)
                    for item in content
                ).strip()
    return ""


def make_remember_node(llm, *, store: BaseStore | None = None):
    """Create a write-flow node extracting & deduplicating durable user facts."""
    extractor = llm.with_structured_output(MemoryDecision)

    def remember_node(
        state: ChatState,
        config: RunnableConfig,
    ) -> dict:
        if store is None:
            return {}

        latest_user_text = _latest_human_text(state.get("messages", []))
        if not latest_user_text:
            return {}

        user_id = str(
            (config or {}).get("configurable", {}).get("user_id", "default-user")
        )
        existing_texts = retrieve_user_memories(store, user_id, limit=30)
        existing_block = (
            "\n".join(f"- {t}" for t in existing_texts)
            if existing_texts
            else "(none yet)"
        )

        prompt = (
            "Decide whether the user's latest message contains any durable, "
            "user-specific facts worth remembering across future conversations "
            "(name, role, tech stack, goals, preferences, constraints).\n"
            "Ignore greetings, thanks, transient requests, and one-off questions.\n"
            "For each candidate memory, set `is_new=False` if it matches, paraphrases, "
            "or is already implied by Existing Memories.\n\n"
            f"Existing Memories:\n{existing_block}\n\n"
            f"Latest User Message:\n{latest_user_text}"
        )
        decision = extractor.invoke([HumanMessage(content=prompt)], config=config)
        new_facts = filter_new_memories(decision, existing_texts)

        ns = memory_namespace(user_id)
        now = _utc_now_iso()
        for fact in new_facts:
            store.put(
                ns,
                str(uuid.uuid4()),
                {"data": fact, "created_at": now},
            )
        return {}

    return remember_node
