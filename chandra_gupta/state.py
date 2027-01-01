"""LangGraph state schema for Chandra-Gupta."""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class ChatState(TypedDict):
    """Shared conversation state passed between LangGraph nodes.

    `add_messages` acts as a reducer: each node returning {"messages": [...]}
    appends to (or updates) the existing history instead of overwriting it.
    """

    messages: Annotated[list[BaseMessage], add_messages]
