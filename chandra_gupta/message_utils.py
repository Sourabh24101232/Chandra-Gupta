"""Pure helpers for normalizing and formatting LangChain/Gemini messages."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage


def extract_text(content: Any) -> str:
    """Extract plain text from string or Gemini block-list message content."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "".join(parts)
    return str(content) if content is not None else ""


def format_messages_for_ui(messages: Sequence[BaseMessage]) -> list[dict[str, str]]:
    """Convert LangGraph state messages into clean UI chat bubbles.

    Skips SystemMessage, ToolMessage, and empty tool-call-only AIMessages so
    resumed conversations never display raw internal payloads.
    """
    formatted: list[dict[str, str]] = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            role = "user"
        elif isinstance(msg, AIMessage):
            role = "assistant"
        else:
            continue

        text = extract_text(msg.content).strip()
        if text:
            formatted.append({"role": role, "content": text})

    return formatted


def make_thread_title(text: str, max_len: int = 36) -> str:
    """Build a short, readable sidebar title from a thread's first prompt."""
    clean = " ".join(text.split())
    if not clean:
        return "New chat"
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 3].rstrip() + "..."
