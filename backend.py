"""Public backend facade for Chandra-Gupta (Stage 3)."""

from __future__ import annotations

from collections.abc import Iterator

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage

from chandra_gupta.graph import build_graph
from chandra_gupta.message_utils import extract_text

# Lazy-compiled default graph so importing backend.py succeeds even before
# GOOGLE_API_KEY is configured, and fails clearly only when invoked.
_chatbot = None


def get_chatbot():
    """Return the singleton compiled LangGraph chatbot."""
    global _chatbot
    if _chatbot is None:
        _chatbot = build_graph()
    return _chatbot


def invoke_chat(user_text: str, thread_id: str = "default-thread") -> str:
    """Send one user message on `thread_id` and return the assistant reply."""
    config = {"configurable": {"thread_id": str(thread_id)}}
    result = get_chatbot().invoke(
        {"messages": [HumanMessage(content=user_text)]},
        config=config,
    )
    last_message = result["messages"][-1]
    return extract_text(last_message.content)


def stream_chat(user_text: str, thread_id: str = "default-thread") -> Iterator[str]:
    """Stream non-empty assistant text chunks for one user turn."""
    config = {"configurable": {"thread_id": str(thread_id)}}
    for message_chunk, _metadata in get_chatbot().stream(
        {"messages": [HumanMessage(content=user_text)]},
        config=config,
        stream_mode="messages",
    ):
        if isinstance(message_chunk, (AIMessageChunk, AIMessage)):
            text = extract_text(message_chunk.content)
            if text:
                yield text


__all__ = ["get_chatbot", "invoke_chat", "stream_chat"]


if __name__ == "__main__":
    print("=== Stage 1 Memory & Thread Isolation Check ===")
    print("Thread t1 | Turn 1:", invoke_chat("Hi, my name is Chandra.", thread_id="t1"))
    print("Thread t1 | Turn 2:", invoke_chat("What is my name?", thread_id="t1"))
    print("Thread t2 | Turn 1:", invoke_chat("What is my name?", thread_id="t2"))
