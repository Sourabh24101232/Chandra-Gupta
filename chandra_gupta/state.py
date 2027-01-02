"""LangGraph state schema for Chandra-Gupta."""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class ChatState(TypedDict):
    """Shared conversation state passed between LangGraph nodes.

    - `messages`: appended/updated via the `add_messages` reducer (supports `RemoveMessage`).
    - `summary`: rolling plain-text summary of older trimmed turns (default "").
    """

    messages: Annotated[list[BaseMessage], add_messages]
    summary: str
