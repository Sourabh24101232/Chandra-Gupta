"""Public backend facade for Chandra-Gupta (Stage 13: MCP + Async Engine)."""

from __future__ import annotations

import json
import queue
import uuid
from collections.abc import AsyncIterator, Iterator
from typing import Any, Literal

from langchain_core.documents import Document
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    HumanMessage,
    ToolMessage,
)
from langgraph.types import Command

from chandra_gupta.core.async_runner import submit_async
from chandra_gupta.core.config import settings
from chandra_gupta.persistence.sqlite import (
    create_checkpointer,
    delete_thread,
    get_sqlite_connection,
    init_metadata_tables,
    list_thread_documents,
    list_threads,
    save_document_record,
    upsert_thread,
)
from chandra_gupta.agent.graph import build_async_graph, create_llm
from chandra_gupta.agent.hitl import extract_pending_approval_from_state
from chandra_gupta.agent.mcp_client import load_mcp_tools, load_mcp_tools_async
from chandra_gupta.persistence.postgres import (
    create_postgres_checkpointer,
    create_postgres_pool,
    create_postgres_store,
    delete_user_memory,
    init_postgres_metadata_tables,
    list_user_memories,
    pg_delete_thread,
    pg_list_thread_documents,
    pg_list_threads,
    pg_save_document_record,
    pg_upsert_thread,
)
from chandra_gupta.core.message_utils import (
    extract_text,
    format_messages_for_ui,
    make_thread_title,
)
from chandra_gupta.core.observability import build_run_config, is_tracing_enabled
from chandra_gupta.rag.store import (
    delete_thread_vector_store,
    ingest_documents,
    ingest_file,
    ingest_url,
)
from chandra_gupta.rag.pipeline import build_rag_tool
from chandra_gupta.agent.summarizer import estimate_tokens
from chandra_gupta.agent.tools import RISKY_TOOLS, get_builtin_tools, get_search_backend_name
from chandra_gupta.rag.youtube import NoteStyle, build_youtube_notes_tool, generate_notes

# Lazy-initialized persistence (Postgres primary, SQLite zero-Docker fallback).
_backend_kind: str | None = None  # "postgres" | "sqlite"
_pg_pool = None
_db_conn = None
_checkpointer = None
_store = None
_persistence_error: str = ""
_llm = None
_tools = None
_mcp_statuses: list[dict[str, Any]] = []
_chatbot = None


def _init_persistence() -> None:
    """Connect to unified Postgres in Docker; fall back cleanly to SQLite dev mode."""
    global _backend_kind, _pg_pool, _db_conn, _checkpointer, _store, _persistence_error
    if _backend_kind is not None:
        return

    if settings.postgres_uri:
        try:
            pool = create_postgres_pool(settings.postgres_uri)
            init_postgres_metadata_tables(pool)
            checkpointer = create_postgres_checkpointer(pool)
            store = (
                create_postgres_store(pool)
                if settings.enable_long_term_memory
                else None
            )
            _pg_pool = pool
            _checkpointer = checkpointer
            _store = store
            _backend_kind = "postgres"
            _persistence_error = ""
            return
        except Exception as exc:
            _persistence_error = f"Postgres unavailable ({exc}); using SQLite fallback."

    _db_conn = get_sqlite_connection()
    init_metadata_tables(_db_conn)
    _checkpointer = create_checkpointer(_db_conn)
    _store = None
    _backend_kind = "sqlite"


def _meta_upsert_thread(thread_id: str, title: str | None = None) -> None:
    if _backend_kind == "postgres":
        pg_upsert_thread(_pg_pool, thread_id, title=title)
    else:
        upsert_thread(_db_conn, thread_id, title=title)


def _meta_list_threads() -> list[dict[str, str]]:
    if _backend_kind == "postgres":
        return pg_list_threads(_pg_pool)
    return list_threads(_db_conn)


def _meta_save_doc(thread_id: str, **summary: Any) -> None:
    if _backend_kind == "postgres":
        pg_save_document_record(_pg_pool, thread_id=thread_id, **summary)
    else:
        save_document_record(_db_conn, thread_id=thread_id, **summary)


def _meta_list_docs(thread_id: str) -> list[dict[str, Any]]:
    if _backend_kind == "postgres":
        return pg_list_thread_documents(_pg_pool, thread_id)
    return list_thread_documents(_db_conn, thread_id)


def _index_docs_for_thread(
    docs: list[Document],
    *,
    thread_id: str,
    source_name: str,
    source_type: str,
) -> dict[str, Any]:
    """Shared callback that indexes docs into Hybrid RAG and records metadata."""
    tid = str(thread_id)
    summary = ingest_documents(
        docs,
        thread_id=tid,
        source_name=source_name,
        source_type=source_type,
    )
    _meta_upsert_thread(tid)
    _meta_save_doc(tid, **summary)
    return summary


def _ensure_initialized() -> None:
    """Initialize persistence, LLM, built-in + MCP tools, and async graph."""
    global _llm, _tools, _mcp_statuses, _chatbot
    _init_persistence()
    if _chatbot is not None and _tools is not None and _llm is not None:
        return
    if _llm is None:
        _llm = create_llm()
    if _tools is None:
        mcp_tools, statuses = load_mcp_tools()
        _mcp_statuses = statuses
        _tools = [
            *get_builtin_tools(),
            build_rag_tool(_llm),
            build_youtube_notes_tool(
                _llm,
                index_transcript_callback=_index_docs_for_thread,
            ),
            *mcp_tools,
        ]
    if _chatbot is None:
        _chatbot = build_async_graph(
            checkpointer=_checkpointer,
            tools=_tools,
            risky_tools=RISKY_TOOLS,
            store=_store,
        )


async def ainitialize_backend() -> None:
    """Async-native startup initializer for FastAPI lifespan.

    Loads MCP tools directly on the caller's running event loop while reusing
    the existing persistence pool, LLM, and compiled async graph.
    """
    global _llm, _tools, _mcp_statuses, _chatbot
    _init_persistence()
    if _chatbot is not None and _tools is not None and _llm is not None:
        return
    if _llm is None:
        _llm = create_llm()
    if _tools is None:
        mcp_tools, statuses = await load_mcp_tools_async()
        _mcp_statuses = statuses
        _tools = [
            *get_builtin_tools(),
            build_rag_tool(_llm),
            build_youtube_notes_tool(
                _llm,
                index_transcript_callback=_index_docs_for_thread,
            ),
            *mcp_tools,
        ]
    if _chatbot is None:
        _chatbot = build_async_graph(
            checkpointer=_checkpointer,
            tools=_tools,
            risky_tools=RISKY_TOOLS,
            store=_store,
        )


def shutdown_backend() -> None:
    """Close open database pools/connections cleanly on server shutdown."""
    global _backend_kind, _pg_pool, _db_conn, _checkpointer, _store
    global _persistence_error, _llm, _tools, _mcp_statuses, _chatbot

    if _pg_pool is not None:
        try:
            _pg_pool.close()
        except Exception:
            pass
    if _db_conn is not None:
        try:
            _db_conn.close()
        except Exception:
            pass

    _backend_kind = None
    _pg_pool = None
    _db_conn = None
    _checkpointer = None
    _store = None
    _persistence_error = ""
    _llm = None
    _tools = None
    _mcp_statuses = []
    _chatbot = None


def get_chatbot():
    """Return the singleton compiled LangGraph chatbot."""
    _ensure_initialized()
    return _chatbot


def get_persistence_status() -> dict[str, Any]:
    """Return active database backend and LTM status (never exposes credentials)."""
    _init_persistence()
    return {
        "backend": _backend_kind,
        "ltm_enabled": _store is not None,
        "error": _persistence_error,
    }


def get_mcp_status() -> list[dict[str, Any]]:
    """Return connection status for each configured MCP server."""
    _ensure_initialized()
    return list(_mcp_statuses)


def get_tracing_status() -> dict[str, str | bool]:
    """Return safe LangSmith tracing status (never exposes the API key)."""
    return {
        "enabled": is_tracing_enabled(),
        "project": settings.langsmith_project,
    }


def get_tools_summary() -> list[dict[str, Any]]:
    """Return safe display metadata for active built-in, RAG, and MCP tools."""
    active = _tools if _tools is not None else get_builtin_tools()
    search_backend = get_search_backend_name()
    summary: list[dict[str, Any]] = []
    for t in active:
        desc = (t.description or "").strip().splitlines()[0]
        if t.name in {"web_search", "tavily_search"}:
            desc = f"{desc} [{search_backend}]"
        meta = getattr(t, "metadata", None) or {}
        mcp_server = meta.get("mcp_server")
        source = f"mcp:{mcp_server}" if mcp_server else "builtin"
        summary.append(
            {
                "name": t.name,
                "description": desc,
                "source": source,
                "requires_approval": t.name in RISKY_TOOLS,
            }
        )
    return summary


def get_memories(user_id: str) -> list[dict[str, Any]]:
    """Return stored long-term memories for `user_id`."""
    _init_persistence()
    return list_user_memories(_store, user_id)


def remove_memory(user_id: str, memory_id: str) -> None:
    """Delete a single long-term memory entry for `user_id`."""
    _init_persistence()
    delete_user_memory(_store, user_id, memory_id)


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
        "estimated_tokens": estimate_tokens(messages)
        + (max(1, len(summary) // 4) if summary else 0),
    }


def get_pending_approval(thread_id: str) -> dict[str, Any] | None:
    """Return the paused HITL approval payload for `thread_id`, or None."""
    state = get_chatbot().get_state(
        build_run_config(thread_id, run_name="check_pending_approval")
    )
    return extract_pending_approval_from_state(state)


def _record_user_turn(thread_id: str, user_text: str) -> None:
    """Insert thread row with a readable title on first turn, or bump updated_at."""
    _ensure_initialized()
    existing = {row["thread_id"]: row["title"] for row in _meta_list_threads()}
    current_title = existing.get(thread_id)
    if current_title is None or current_title == "New chat":
        _meta_upsert_thread(thread_id, title=make_thread_title(user_text))
    else:
        _meta_upsert_thread(thread_id)


def new_thread_id() -> str:
    """Generate a new string thread identifier."""
    return str(uuid.uuid4())


def list_all_threads() -> list[dict[str, str]]:
    """List persisted threads ordered most-recently-updated first."""
    _init_persistence()
    return _meta_list_threads()


def remove_thread(thread_id: str) -> None:
    """Delete a thread, its metadata, checkpoints, and vector store."""
    _init_persistence()
    tid = str(thread_id)
    if _backend_kind == "postgres":
        pg_delete_thread(_pg_pool, _checkpointer, tid)
    else:
        delete_thread(_db_conn, _checkpointer, tid)
    delete_thread_vector_store(tid)


def get_thread_messages(thread_id: str) -> list[dict[str, str]]:
    """Load and format persisted messages for a thread from checkpoints."""
    state = get_chatbot().get_state(
        build_run_config(thread_id, run_name="load_thread")
    )
    messages = state.values.get("messages", []) if state and state.values else []
    return format_messages_for_ui(messages)


def ingest_uploaded_file(
    file_bytes: bytes,
    filename: str,
    thread_id: str,
) -> dict[str, Any]:
    """Ingest an uploaded document and persist metadata."""
    _ensure_initialized()
    tid = str(thread_id)
    summary = ingest_file(file_bytes, thread_id=tid, filename=filename)
    _meta_upsert_thread(tid)
    _meta_save_doc(tid, **summary)
    return summary


def ingest_web_url(url: str, thread_id: str) -> dict[str, Any]:
    """Fetch, validate, index a public web URL, and persist metadata."""
    _ensure_initialized()
    tid = str(thread_id)
    summary = ingest_url(url, thread_id=tid)
    _meta_upsert_thread(tid)
    _meta_save_doc(tid, **summary)
    return summary


def generate_youtube_notes(
    url: str,
    thread_id: str,
    *,
    index_for_qa: bool = True,
    style: NoteStyle = "detailed",
) -> dict[str, Any]:
    """Generate detailed YouTube notes and optionally index transcript for RAG Q&A."""
    _ensure_initialized()
    tid = str(thread_id)
    config = build_run_config(
        tid,
        run_name="youtube_notes",
        tags=["chandra-gupta", "youtube", style],
    )
    result = generate_notes(url, _llm, style=style, config=config)

    indexed_summary = None
    if index_for_qa:
        doc = Document(
            page_content=result["transcript_text"],
            metadata={
                "source": result["url"],
                "source_type": "youtube",
                "video_id": result["video_id"],
            },
        )
        indexed_summary = _index_docs_for_thread(
            [doc],
            thread_id=tid,
            source_name=f"youtube:{result['video_id']}",
            source_type="youtube",
        )
        _meta_upsert_thread(
            tid,
            title=make_thread_title(f"YouTube: {result['video_id']}"),
        )

    return {
        **result,
        "indexed_for_qa": indexed_summary is not None,
        "indexed_chunks": indexed_summary["chunk_count"] if indexed_summary else 0,
    }


def get_thread_documents(thread_id: str) -> list[dict[str, Any]]:
    """Return indexed knowledge sources for `thread_id`."""
    _init_persistence()
    return _meta_list_docs(str(thread_id))


def _parse_rag_meta(content: Any) -> dict[str, Any] | None:
    """Extract structured RAG verification metadata from rag_tool's ToolMessage."""
    if isinstance(content, dict) and "verdict" in content:
        return content
    if isinstance(content, str):
        try:
            parsed = json.loads(content)
            if isinstance(parsed, dict) and "verdict" in parsed:
                return parsed
        except (ValueError, TypeError):
            return None
    return None


async def _astream_graph_events(
    graph_input: Any,
    tid: str,
    config: dict[str, Any],
) -> AsyncIterator[tuple[str, Any]]:
    """Async-native event stream used by FastAPI SSE and bridged for Streamlit."""
    seen_tool_calls: set[str] = set()

    async for message_chunk, metadata in get_chatbot().astream(
        graph_input,
        config=config,
        stream_mode="messages",
    ):
        node_name = (metadata or {}).get("langgraph_node")

        if isinstance(message_chunk, ToolMessage):
            tool_name = getattr(message_chunk, "name", None) or "tool"
            if tool_name == "rag_tool":
                rag_meta = _parse_rag_meta(message_chunk.content)
                if rag_meta is not None:
                    yield ("rag_meta", rag_meta)
            yield ("tool_end", tool_name)
            continue

        if node_name != "chat_node":
            continue

        for tc in getattr(message_chunk, "tool_call_chunks", None) or []:
            tc_name = tc.get("name")
            tc_id = tc.get("id") or tc_name
            if tc_name and tc_id not in seen_tool_calls:
                seen_tool_calls.add(tc_id)
                yield ("tool_start", tc_name)

        if isinstance(message_chunk, (AIMessageChunk, AIMessage)):
            text = extract_text(message_chunk.content)
            if text:
                yield ("token", text)

    pending = get_pending_approval(tid)
    if pending is not None:
        yield ("approval_required", pending)


async def astream_chat_events(
    user_text: str,
    thread_id: str = "default-thread",
    user_id: str = "default-user",
) -> AsyncIterator[tuple[str, Any]]:
    """Async-native stream of `(event_type, value)` tuples for one user turn."""
    tid = str(thread_id)
    _record_user_turn(tid, user_text)
    config = build_run_config(
        tid,
        user_id=user_id,
        run_name="chat_turn",
        tags=["chandra-gupta", "stream"],
    )
    async for event in _astream_graph_events(
        {"messages": [HumanMessage(content=user_text)]},
        tid,
        config,
    ):
        yield event


async def aresume_approval_events(
    thread_id: str,
    action: Literal["approve", "reject"],
    reason: str = "",
    user_id: str = "default-user",
) -> AsyncIterator[tuple[str, Any]]:
    """Async-native stream resuming a paused HITL interrupt."""
    tid = str(thread_id)
    config = build_run_config(
        tid,
        user_id=user_id,
        run_name="hitl_resume",
        tags=["chandra-gupta", "hitl", action],
    )
    async for event in _astream_graph_events(
        Command(resume={"action": action, "reason": reason}),
        tid,
        config,
    ):
        yield event


def _bridge_async_events(
    async_iter: AsyncIterator[tuple[str, Any]],
) -> Iterator[tuple[str, Any]]:
    """Bridge an AsyncIterator onto a sync generator via a thread-safe Queue."""
    event_queue: queue.Queue = queue.Queue()

    async def _pump() -> None:
        try:
            async for item in async_iter:
                event_queue.put(("event", item))
        except Exception as exc:
            event_queue.put(("error", exc))
        finally:
            event_queue.put(("done", None))

    submit_async(_pump())

    while True:
        kind, payload = event_queue.get()
        if kind == "done":
            break
        if kind == "error":
            raise payload
        yield payload


def stream_chat_events(
    user_text: str,
    thread_id: str = "default-thread",
    user_id: str = "default-user",
) -> Iterator[tuple[str, Any]]:
    """Sync wrapper around `astream_chat_events` for Streamlit."""
    yield from _bridge_async_events(
        astream_chat_events(user_text, thread_id=thread_id, user_id=user_id)
    )


def resume_approval_events(
    thread_id: str,
    action: Literal["approve", "reject"],
    reason: str = "",
    user_id: str = "default-user",
) -> Iterator[tuple[str, Any]]:
    """Sync wrapper around `aresume_approval_events` for Streamlit."""
    yield from _bridge_async_events(
        aresume_approval_events(thread_id, action=action, reason=reason, user_id=user_id)
    )


def invoke_chat(
    user_text: str,
    thread_id: str = "default-thread",
    user_id: str = "default-user",
) -> str:
    """Send one user message on `thread_id` and return the assistant reply."""
    tokens = [
        value
        for event_type, value in stream_chat_events(
            user_text, thread_id=thread_id, user_id=user_id
        )
        if event_type == "token"
    ]
    return "".join(tokens)


def stream_chat(
    user_text: str,
    thread_id: str = "default-thread",
    user_id: str = "default-user",
) -> Iterator[str]:
    """Stream non-empty assistant text chunks emitted by `chat_node` only."""
    for event_type, value in stream_chat_events(
        user_text, thread_id=thread_id, user_id=user_id
    ):
        if event_type == "token":
            yield value


__all__ = [
    "ainitialize_backend",
    "aresume_approval_events",
    "astream_chat_events",
    "generate_youtube_notes",
    "get_chatbot",
    "get_mcp_status",
    "get_memories",
    "get_pending_approval",
    "get_persistence_status",
    "get_thread_context_info",
    "get_thread_documents",
    "get_thread_messages",
    "get_tools_summary",
    "get_tracing_status",
    "ingest_uploaded_file",
    "ingest_web_url",
    "invoke_chat",
    "list_all_threads",
    "new_thread_id",
    "remove_memory",
    "remove_thread",
    "resume_approval_events",
    "shutdown_backend",
    "stream_chat",
    "stream_chat_events",
]
