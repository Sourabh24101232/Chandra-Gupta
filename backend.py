"""Public backend facade for Chandra-Gupta (Stage 7)."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from typing import Any

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage

from chandra_gupta.config import settings
from chandra_gupta.db import (
    create_checkpointer,
    delete_thread,
    get_sqlite_connection,
    init_metadata_tables,
    list_threads,
    upsert_thread,
)
from chandra_gupta.graph import build_graph
from chandra_gupta.message_utils import (
    extract_text,
    format_messages_for_ui,
    make_thread_title,
)
from chandra_gupta.observability import build_run_config, is_tracing_enabled
from chandra_gupta.summarizer import estimate_tokens

# Lazy-initialized SQLite connection, checkpointer, and compiled graph.
_db_conn = None
_checkpointer = None
_chatbot = None


def _ensure_initialized() -> None:
    """Initialize SQLite connection, metadata schema, checkpointer, and graph."""
    global _db_conn, _checkpointer, _chatbot
    if _chatbot is not None and _db_conn is not None and _checkpointer is not None:
        return
    if _db_conn is None:
        _db_conn = get_sqlite_connection()
        init_metadata_tables(_db_conn)
    if _checkpointer is None:
        _checkpointer = create_checkpointer(_db_conn)
    if _chatbot is None:
        _chatbot = build_graph(checkpointer=_checkpointer)


def get_chatbot():
    """Return the singleton compiled LangGraph chatbot."""
    _ensure_initialized()
    return _chatbot


def get_tracing_status() -> dict[str, str | bool]:
    """Return safe LangSmith tracing status (never exposes the API key)."""
    return {
        "enabled": is_tracing_enabled(),
        "project": settings.langsmith_project,
    }


def get_thread_context_info(thread_id: str) -> dict[str, Any]:
    """Return compact context-budget stats and rolling summary for a thread."""
    state = get_chatbot().get_state(
        build_run_config(thread_id, run_name="load_context_info")
    )
    values = state.values if state and state.values else {}
    messages = values.get("messages", [])
    summary = (values.get("summary") or "").strip()
    return {
        "has_summary": bool(summary),
        "summary": summary,
        "message_count": len(messages),
        "estimated_tokens": estimate_tokens(messages) + (max(1, len(summary) // 4) if summary else 0),
    }


def _record_user_turn(thread_id: str, user_text: str) -> None:
    """Insert thread row with a readable title on first turn, or bump updated_at."""
    _ensure_initialized()
    existing = {row["thread_id"]: row["title"] for row in list_threads(_db_conn)}
    current_title = existing.get(thread_id)
    if current_title is None or current_title == "New chat":
        upsert_thread(_db_conn, thread_id, title=make_thread_title(user_text))
    else:
        upsert_thread(_db_conn, thread_id)


def new_thread_id() -> str:
    """Generate a new string thread identifier."""
    return str(uuid.uuid4())


def list_all_threads() -> list[dict[str, str]]:
    """List persisted threads ordered most-recently-updated first."""
    _ensure_initialized()
    return list_threads(_db_conn)


def remove_thread(thread_id: str) -> None:
    """Delete a thread and all of its SQLite checkpoints."""
    _ensure_initialized()
    delete_thread(_db_conn, _checkpointer, str(thread_id))


def get_thread_messages(thread_id: str) -> list[dict[str, str]]:
    """Load and format persisted messages for a thread from SQLite checkpoints."""
    state = get_chatbot().get_state(
        build_run_config(thread_id, run_name="load_thread")
    )
    messages = state.values.get("messages", []) if state and state.values else []
    return format_messages_for_ui(messages)


def invoke_chat(user_text: str, thread_id: str = "default-thread") -> str:
    """Send one user message on `thread_id` and return the assistant reply."""
    tid = str(thread_id)
    _record_user_turn(tid, user_text)
    config = build_run_config(
        tid,
        run_name="chat_turn",
        tags=["chandra-gupta", "invoke"],
    )
    result = get_chatbot().invoke(
        {"messages": [HumanMessage(content=user_text)]},
        config=config,
    )
    last_message = result["messages"][-1]
    return extract_text(last_message.content)


def stream_chat(user_text: str, thread_id: str = "default-thread") -> Iterator[str]:
    """Stream non-empty assistant text chunks emitted by `chat_node` only.

    Filtering by `metadata["langgraph_node"] == "chat_node"` prevents background
    nodes like `summarize_node` from leaking internal text into the chat bubble.
    """
    tid = str(thread_id)
    _record_user_turn(tid, user_text)
    config = build_run_config(
        tid,
        run_name="chat_turn",
        tags=["chandra-gupta", "stream"],
    )
    for message_chunk, metadata in get_chatbot().stream(
        {"messages": [HumanMessage(content=user_text)]},
        config=config,
        stream_mode="messages",
    ):
        node_name = (metadata or {}).get("langgraph_node")
        if node_name != "chat_node":
            continue
        if isinstance(message_chunk, (AIMessageChunk, AIMessage)):
            text = extract_text(message_chunk.content)
            if text:
                yield text


__all__ = [
    "get_chatbot",
    "get_thread_context_info",
    "get_thread_messages",
    "get_tracing_status",
    "invoke_chat",
    "list_all_threads",
    "new_thread_id",
    "remove_thread",
    "stream_chat",
]


if __name__ == "__main__":
    print("=== Stage 7 Context Management Check ===")
    print("Tracing:", get_tracing_status())
    print("Thread t1 | Turn 1:", invoke_chat("Hi, my name is Chandra.", thread_id="t1"))
    print("Context info:", get_thread_context_info("t1"))
