"""Public backend facade for Chandra-Gupta (Stage 11)."""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator
from typing import Any, Literal

from langchain_core.documents import Document
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    HumanMessage,
    ToolMessage,
)
from langgraph.types import Command

from chandra_gupta.config import settings
from chandra_gupta.db import (
    create_checkpointer,
    delete_thread,
    get_sqlite_connection,
    init_metadata_tables,
    list_thread_documents,
    list_threads,
    save_document_record,
    upsert_thread,
)
from chandra_gupta.graph import build_graph, create_llm
from chandra_gupta.hitl import extract_pending_approval_from_state
from chandra_gupta.message_utils import (
    extract_text,
    format_messages_for_ui,
    make_thread_title,
)
from chandra_gupta.observability import build_run_config, is_tracing_enabled
from chandra_gupta.rag import (
    delete_thread_vector_store,
    ingest_documents,
    ingest_file,
    ingest_url,
)
from chandra_gupta.rag_graph import build_rag_tool
from chandra_gupta.summarizer import estimate_tokens
from chandra_gupta.tools import RISKY_TOOLS, get_builtin_tools, get_search_backend_name
from chandra_gupta.youtube import NoteStyle, build_youtube_notes_tool, generate_notes

# Lazy-initialized SQLite connection, checkpointer, LLM, tools, and graph.
_db_conn = None
_checkpointer = None
_llm = None
_tools = None
_chatbot = None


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
    upsert_thread(_db_conn, tid)
    save_document_record(_db_conn, thread_id=tid, **summary)
    return summary


def _ensure_initialized() -> None:
    """Initialize SQLite connection, metadata schema, checkpointer, tools, and graph."""
    global _db_conn, _checkpointer, _llm, _tools, _chatbot
    if (
        _chatbot is not None
        and _db_conn is not None
        and _checkpointer is not None
        and _tools is not None
        and _llm is not None
    ):
        return
    if _db_conn is None:
        _db_conn = get_sqlite_connection()
        init_metadata_tables(_db_conn)
    if _checkpointer is None:
        _checkpointer = create_checkpointer(_db_conn)
    if _llm is None:
        _llm = create_llm()
    if _tools is None:
        _tools = [
            *get_builtin_tools(),
            build_rag_tool(_llm),
            build_youtube_notes_tool(
                _llm,
                index_transcript_callback=_index_docs_for_thread,
            ),
        ]
    if _chatbot is None:
        _chatbot = build_graph(
            checkpointer=_checkpointer,
            tools=_tools,
            risky_tools=RISKY_TOOLS,
        )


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


def get_tools_summary() -> list[dict[str, Any]]:
    """Return safe display metadata for active tools including HITL policy."""
    active = _tools if _tools is not None else get_builtin_tools()
    search_backend = get_search_backend_name()
    summary: list[dict[str, Any]] = []
    for t in active:
        desc = (t.description or "").strip().splitlines()[0]
        if t.name in {"web_search", "tavily_search"}:
            desc = f"{desc} [{search_backend}]"
        summary.append(
            {
                "name": t.name,
                "description": desc,
                "requires_approval": t.name in RISKY_TOOLS,
            }
        )
    return summary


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
    """Delete a thread, its SQLite records, checkpoints, and vector store."""
    _ensure_initialized()
    tid = str(thread_id)
    delete_thread(_db_conn, _checkpointer, tid)
    delete_thread_vector_store(tid)


def get_thread_messages(thread_id: str) -> list[dict[str, str]]:
    """Load and format persisted messages for a thread from SQLite checkpoints."""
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
    """Ingest an uploaded document and persist metadata in SQLite."""
    _ensure_initialized()
    tid = str(thread_id)
    summary = ingest_file(file_bytes, thread_id=tid, filename=filename)
    upsert_thread(_db_conn, tid)
    save_document_record(_db_conn, thread_id=tid, **summary)
    return summary


def ingest_web_url(url: str, thread_id: str) -> dict[str, Any]:
    """Fetch, validate, index a public web URL, and persist metadata in SQLite."""
    _ensure_initialized()
    tid = str(thread_id)
    summary = ingest_url(url, thread_id=tid)
    upsert_thread(_db_conn, tid)
    save_document_record(_db_conn, thread_id=tid, **summary)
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
        upsert_thread(
            _db_conn,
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
    _ensure_initialized()
    return list_thread_documents(_db_conn, str(thread_id))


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


def _stream_graph_events(
    graph_input: Any,
    tid: str,
    config: dict[str, Any],
) -> Iterator[tuple[str, Any]]:
    """Shared event parser for both normal chat turns and HITL resumes."""
    seen_tool_calls: set[str] = set()

    for message_chunk, metadata in get_chatbot().stream(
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


def stream_chat_events(
    user_text: str,
    thread_id: str = "default-thread",
) -> Iterator[tuple[str, Any]]:
    """Yield UI-agnostic `(event_type, value)` tuples for one user turn."""
    tid = str(thread_id)
    _record_user_turn(tid, user_text)
    config = build_run_config(
        tid,
        run_name="chat_turn",
        tags=["chandra-gupta", "stream"],
    )
    yield from _stream_graph_events(
        {"messages": [HumanMessage(content=user_text)]},
        tid,
        config,
    )


def resume_approval_events(
    thread_id: str,
    action: Literal["approve", "reject"],
    reason: str = "",
) -> Iterator[tuple[str, Any]]:
    """Resume a paused HITL interrupt with user approval or rejection."""
    tid = str(thread_id)
    config = build_run_config(
        tid,
        run_name="hitl_resume",
        tags=["chandra-gupta", "hitl", action],
    )
    yield from _stream_graph_events(
        Command(resume={"action": action, "reason": reason}),
        tid,
        config,
    )


def stream_chat(user_text: str, thread_id: str = "default-thread") -> Iterator[str]:
    """Stream non-empty assistant text chunks emitted by `chat_node` only."""
    for event_type, value in stream_chat_events(user_text, thread_id=thread_id):
        if event_type == "token":
            yield value


__all__ = [
    "generate_youtube_notes",
    "get_chatbot",
    "get_pending_approval",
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
    "remove_thread",
    "resume_approval_events",
    "stream_chat",
    "stream_chat_events",
]
