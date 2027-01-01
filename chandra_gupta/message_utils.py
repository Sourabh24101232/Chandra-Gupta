"""Pure helpers for normalizing LangChain/Gemini message content."""

from __future__ import annotations

from typing import Any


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
