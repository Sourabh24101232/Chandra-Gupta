"""Typed FastAPI + Server-Sent Events (SSE) serving layer for Chandra-Gupta (Stage 14)."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

import engine as backend
from chandra_gupta.core.config import settings

logger = logging.getLogger(__name__)

_ALLOWED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".txt", ".md", ".docx"})
_SSE_HEADERS: dict[str, str] = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


# ------------------------------ Pydantic Schemas -----------------------------
class PersistenceStatus(BaseModel):
    backend: str | None
    ltm_enabled: bool
    error: str = ""


class McpServerStatus(BaseModel):
    server: str
    transport: str
    status: str
    tool_names: list[str] = Field(default_factory=list)
    error: str = ""


class TracingStatus(BaseModel):
    enabled: bool
    project: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    persistence: PersistenceStatus
    mcp_servers: list[McpServerStatus]
    tracing: TracingStatus
    startup_error: str = ""


class ChatStreamRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=32000)
    thread_id: str | None = None
    user_id: str = Field(default="default-user", min_length=1, max_length=128)


class ThreadSummary(BaseModel):
    thread_id: str
    title: str
    updated_at: str


class ContextInfo(BaseModel):
    has_summary: bool
    summary: str
    message_count: int
    estimated_tokens: int


class ThreadMessagesResponse(BaseModel):
    thread_id: str
    messages: list[dict[str, Any]]
    context: ContextInfo


class IngestUrlRequest(BaseModel):
    url: str = Field(..., min_length=1, max_length=2048)
    thread_id: str = Field(..., min_length=1, max_length=128)


class DocumentRecord(BaseModel):
    source_name: str
    source_type: str
    item_count: int
    chunk_count: int
    created_at: str | None = None


class YouTubeNotesRequest(BaseModel):
    url: str = Field(..., min_length=1, max_length=2048)
    thread_id: str | None = None
    style: Literal["detailed", "exam_prep", "executive"] = "detailed"
    index_for_qa: bool = True


class YouTubeNotesResponse(BaseModel):
    thread_id: str
    video_id: str
    url: str
    duration_label: str
    chunk_count: int
    notes_markdown: str
    indexed_for_qa: bool
    indexed_chunks: int


class ApprovalResumeRequest(BaseModel):
    action: Literal["approve", "reject"]
    reason: str = Field(default="", max_length=1000)
    user_id: str = Field(default="default-user", min_length=1, max_length=128)


class PendingApprovalResponse(BaseModel):
    thread_id: str
    pending: bool
    approval: dict[str, Any] | None = None


class MemoryRecord(BaseModel):
    id: str
    text: str
    created_at: str = ""


class ToolSummary(BaseModel):
    name: str
    description: str
    source: str
    requires_approval: bool


class StatusResponse(BaseModel):
    ok: bool = True
    message: str


# ------------------------------ SSE Helpers ----------------------------------
def _sse_event(event_type: str, data: Any) -> str:
    payload = json.dumps({"type": event_type, "data": data}, ensure_ascii=False)
    return f"data: {payload}\n\n"


async def _wrap_sse_stream(
    event_iter: AsyncIterator[tuple[str, Any]],
    thread_id: str,
) -> AsyncIterator[str]:
    try:
        async for event_type, value in event_iter:
            yield _sse_event(event_type, value)
        yield _sse_event("done", {"thread_id": thread_id})
    except Exception as exc:
        logger.exception("SSE stream failed for thread_id=%s", thread_id)
        yield _sse_event("error", {"message": str(exc)})


# ------------------------------ App & Lifespan -------------------------------
@asynccontextmanager
async def lifespan(application: FastAPI):
    application.state.startup_error = ""
    try:
        await backend.ainitialize_backend()
    except Exception as exc:
        logger.exception("Backend startup encountered an error")
        application.state.startup_error = str(exc)
    yield
    backend.shutdown_backend()


app = FastAPI(
    title="Chandra-Gupta API",
    description=(
        "Typed FastAPI + SSE service for Self-Reflective RAG (CRAG + Self-RAG), "
        "YouTube notes, durable memory, HITL approvals, and MCP tools."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.api_allowed_origins),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------ Health & Tools -------------------------------
@app.get("/health", response_model=HealthResponse, tags=["system"])
def health_check() -> HealthResponse:
    """Return safe backend, MCP, and tracing status (never exposes secrets)."""
    persistence = backend.get_persistence_status()
    tracing = backend.get_tracing_status()
    startup_error = getattr(app.state, "startup_error", "")

    mcp_servers: list[dict[str, Any]] = []
    if not startup_error:
        try:
            mcp_servers = backend.get_mcp_status()
        except Exception as exc:
            startup_error = str(exc)

    is_degraded = bool(startup_error) or bool(persistence.get("error"))
    return HealthResponse(
        status="degraded" if is_degraded else "ok",
        persistence=PersistenceStatus(**persistence),
        mcp_servers=[McpServerStatus(**srv) for srv in mcp_servers],
        tracing=TracingStatus(**tracing),
        startup_error=startup_error,
    )


@app.get("/tools", response_model=list[ToolSummary], tags=["system"])
def list_tools() -> list[ToolSummary]:
    """List active built-in, RAG, YouTube, and MCP tools with HITL flags."""
    return [ToolSummary(**tool) for tool in backend.get_tools_summary()]


# ------------------------------ Chat (SSE) -----------------------------------
@app.post("/chat/stream", tags=["chat"])
async def chat_stream(req: ChatStreamRequest) -> StreamingResponse:
    """Stream chat tokens, tool events, RAG metadata, and HITL interrupts via SSE."""
    thread_id = (req.thread_id or "").strip() or backend.new_thread_id()
    event_iter = backend.astream_chat_events(
        req.message,
        thread_id=thread_id,
        user_id=req.user_id,
    )
    return StreamingResponse(
        _wrap_sse_stream(event_iter, thread_id=thread_id),
        media_type="text/event-stream",
        headers=_SSE_HEADERS,
    )


# ------------------------------ Threads --------------------------------------
@app.get("/threads", response_model=list[ThreadSummary], tags=["threads"])
def list_threads() -> list[ThreadSummary]:
    """List persisted conversation threads ordered most-recently-updated first."""
    return [ThreadSummary(**row) for row in backend.list_all_threads()]


@app.get(
    "/threads/{thread_id}/messages",
    response_model=ThreadMessagesResponse,
    tags=["threads"],
)
def get_thread_history(thread_id: str) -> ThreadMessagesResponse:
    """Return formatted UI messages and rolling-summary context stats."""
    messages = backend.get_thread_messages(thread_id)
    context = backend.get_thread_context_info(thread_id)
    return ThreadMessagesResponse(
        thread_id=thread_id,
        messages=messages,
        context=ContextInfo(**context),
    )


@app.delete("/threads/{thread_id}", response_model=StatusResponse, tags=["threads"])
def delete_thread(thread_id: str) -> StatusResponse:
    """Delete a thread, its checkpoints, metadata, and vector store."""
    backend.remove_thread(thread_id)
    return StatusResponse(message=f"Deleted thread {thread_id}")


# ------------------------------ Ingestion & Docs -----------------------------
@app.post("/ingest/file", response_model=DocumentRecord, tags=["rag"])
def ingest_file_endpoint(
    thread_id: str = Form(..., min_length=1, max_length=128),
    file: UploadFile = File(...),
) -> DocumentRecord:
    """Upload and index a `.pdf`, `.txt`, `.md`, or `.docx` document."""
    filename = Path(file.filename or "").name
    ext = Path(filename).suffix.lower()
    if not filename or ext not in _ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(_ALLOWED_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext or 'unknown'}'. Allowed: {allowed}",
        )

    max_bytes = settings.max_upload_mb * 1024 * 1024
    file_bytes = file.file.read(max_bytes + 1)
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(file_bytes) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {settings.max_upload_mb} MB.",
        )

    try:
        summary = backend.ingest_uploaded_file(
            file_bytes=file_bytes,
            filename=filename,
            thread_id=thread_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return DocumentRecord(
        source_name=summary["source_name"],
        source_type=summary["source_type"],
        item_count=summary["item_count"],
        chunk_count=summary["chunk_count"],
        created_at=summary.get("created_at"),
    )


@app.post("/ingest/url", response_model=DocumentRecord, tags=["rag"])
def ingest_url_endpoint(req: IngestUrlRequest) -> DocumentRecord:
    """Validate (SSRF-safe), fetch, and index a public web URL."""
    try:
        summary = backend.ingest_web_url(url=req.url, thread_id=req.thread_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return DocumentRecord(
        source_name=summary["source_name"],
        source_type=summary["source_type"],
        item_count=summary["item_count"],
        chunk_count=summary["chunk_count"],
        created_at=summary.get("created_at"),
    )


@app.get(
    "/threads/{thread_id}/documents",
    response_model=list[DocumentRecord],
    tags=["rag"],
)
def list_thread_docs(thread_id: str) -> list[DocumentRecord]:
    """List indexed knowledge-base sources attached to `thread_id`."""
    docs = backend.get_thread_documents(thread_id)
    return [
        DocumentRecord(
            source_name=doc["source_name"],
            source_type=doc["source_type"],
            item_count=doc["item_count"],
            chunk_count=doc["chunk_count"],
            created_at=doc.get("created_at"),
        )
        for doc in docs
    ]


# ------------------------------ YouTube Notes --------------------------------
@app.post("/youtube/notes", response_model=YouTubeNotesResponse, tags=["youtube"])
def youtube_notes_endpoint(req: YouTubeNotesRequest) -> YouTubeNotesResponse:
    """Fetch a YouTube transcript, generate Markdown notes, and optionally index it."""
    thread_id = (req.thread_id or "").strip() or backend.new_thread_id()
    try:
        result = backend.generate_youtube_notes(
            url=req.url,
            thread_id=thread_id,
            index_for_qa=req.index_for_qa,
            style=req.style,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return YouTubeNotesResponse(
        thread_id=thread_id,
        video_id=result["video_id"],
        url=result["url"],
        duration_label=result["duration_label"],
        chunk_count=result["chunk_count"],
        notes_markdown=result["notes_markdown"],
        indexed_for_qa=result["indexed_for_qa"],
        indexed_chunks=result["indexed_chunks"],
    )


# ------------------------------ HITL Approvals -------------------------------
@app.get(
    "/approvals/{thread_id}",
    response_model=PendingApprovalResponse,
    tags=["hitl"],
)
def get_approval_status(thread_id: str) -> PendingApprovalResponse:
    """Return any paused HITL approval request for `thread_id`."""
    approval = backend.get_pending_approval(thread_id)
    return PendingApprovalResponse(
        thread_id=thread_id,
        pending=approval is not None,
        approval=approval,
    )


@app.post("/approvals/{thread_id}/resume", tags=["hitl"])
async def resume_approval_stream(
    thread_id: str,
    req: ApprovalResumeRequest,
) -> StreamingResponse:
    """Resume a paused HITL approval interrupt and stream follow-up events via SSE."""
    event_iter = backend.aresume_approval_events(
        thread_id=thread_id,
        action=req.action,
        reason=req.reason,
        user_id=req.user_id,
    )
    return StreamingResponse(
        _wrap_sse_stream(event_iter, thread_id=thread_id),
        media_type="text/event-stream",
        headers=_SSE_HEADERS,
    )


# ------------------------------ Long-Term Memory -----------------------------
@app.get("/memories/{user_id}", response_model=list[MemoryRecord], tags=["memory"])
def list_memories(user_id: str) -> list[MemoryRecord]:
    """List deduplicated long-term memories stored for `user_id`."""
    return [MemoryRecord(**mem) for mem in backend.get_memories(user_id)]


@app.delete(
    "/memories/{user_id}/{memory_id}",
    response_model=StatusResponse,
    tags=["memory"],
)
def delete_memory(user_id: str, memory_id: str) -> StatusResponse:
    """Delete a single long-term memory entry for `user_id`."""
    backend.remove_memory(user_id, memory_id)
    return StatusResponse(message=f"Deleted memory {memory_id} for {user_id}")
