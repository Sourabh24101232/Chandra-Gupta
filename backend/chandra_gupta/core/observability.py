"""Centralized LangSmith observability config helpers."""

from __future__ import annotations

from typing import Any

from chandra_gupta.core.config import settings


def is_tracing_enabled() -> bool:
    """Return True only when both the tracing flag and API key are configured."""
    return bool(settings.langsmith_tracing and settings.langsmith_api_key)


def build_run_config(
    thread_id: str,
    *,
    user_id: str = "default-user",
    run_name: str = "chat_turn",
    tags: list[str] | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a LangGraph RunnableConfig enriched with LangSmith metadata."""
    tid = str(thread_id)
    uid = str(user_id).strip() or "default-user"
    metadata: dict[str, Any] = {
        "thread_id": tid,
        "user_id": uid,
        "model": settings.gemini_model,
    }
    if extra_metadata:
        metadata.update(extra_metadata)

    return {
        "configurable": {"thread_id": tid, "user_id": uid},
        "metadata": metadata,
        "tags": list(tags) if tags is not None else ["chandra-gupta"],
        "run_name": run_name,
    }
