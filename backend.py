"""Public backend facade for Chandra-Gupta (Stage 1)."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage

from chandra_gupta.graph import build_graph

# Lazy-compiled default graph so importing backend.py succeeds even before
# GOOGLE_API_KEY is configured, and fails clearly only when invoked.
_chatbot = None


def get_chatbot():
    """Return the singleton compiled LangGraph chatbot."""
    global _chatbot
    if _chatbot is None:
        _chatbot = build_graph()
    return _chatbot


def _content_to_text(content: Any) -> str:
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


def invoke_chat(user_text: str, thread_id: str = "default-thread") -> str:
    """Send one user message on `thread_id` and return the assistant reply."""
    config = {"configurable": {"thread_id": str(thread_id)}}
    result = get_chatbot().invoke(
        {"messages": [HumanMessage(content=user_text)]},
        config=config,
    )
    last_message = result["messages"][-1]
    return _content_to_text(last_message.content)


__all__ = ["get_chatbot", "invoke_chat"]


if __name__ == "__main__":
    print("=== Stage 1 Memory & Thread Isolation Check ===")
    print("Thread t1 | Turn 1:", invoke_chat("Hi, my name is Chandra.", thread_id="t1"))
    print("Thread t1 | Turn 2:", invoke_chat("What is my name?", thread_id="t1"))
    print("Thread t2 | Turn 1:", invoke_chat("What is my name?", thread_id="t2"))
