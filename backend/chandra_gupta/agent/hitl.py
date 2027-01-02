"""Human-in-the-loop (HITL) approval routing and interrupt helpers (Stage 11)."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Set as AbstractSet
from typing import Any, Literal

from langchain_core.messages import BaseMessage, ToolMessage
from langgraph.graph import END
from langgraph.types import Command, interrupt

from chandra_gupta.core.state import ChatState


def extract_pending_tool_calls(message: BaseMessage) -> list[dict[str, Any]]:
    """Extract normalized `{id, name, args}` dicts from an AIMessage's tool_calls."""
    pending: list[dict[str, Any]] = []
    for tc in getattr(message, "tool_calls", None) or []:
        pending.append(
            {
                "id": str(tc.get("id", "")),
                "name": str(tc.get("name", "")),
                "args": dict(tc.get("args") or {}),
            }
        )
    return pending


def has_risky_tool_call(
    message: BaseMessage,
    risky_tools: AbstractSet[str],
) -> bool:
    """Return True if any requested tool call on `message` is in `risky_tools`."""
    return any(
        tc.get("name") in risky_tools
        for tc in (getattr(message, "tool_calls", None) or [])
    )


def route_after_chat(
    state: ChatState,
    risky_tools: AbstractSet[str],
    should_summarize_fn: Callable[[ChatState], bool],
) -> str:
    """Route after `chat_node`: safe tools, approval gate, summarize, or END."""
    messages = state.get("messages", [])
    if messages and getattr(messages[-1], "tool_calls", None):
        if has_risky_tool_call(messages[-1], risky_tools):
            return "approval_node"
        return "tools"
    if should_summarize_fn(state):
        return "summarize_node"
    return END


def make_approval_node(risky_tools: AbstractSet[str]):
    """Build an interrupt-based approval gate node for risky tool calls.

    Important: everything before `interrupt()` must stay pure and side-effect-free
    because LangGraph replays this node from line 1 when resuming.
    """

    def approval_node(
        state: ChatState,
    ) -> Command[Literal["tools", "chat_node"]]:
        messages = state.get("messages", [])
        last_message = messages[-1] if messages else None
        pending_calls = (
            extract_pending_tool_calls(last_message) if last_message is not None else []
        )

        # Pause graph execution and persist exact position in the checkpointer.
        decision = interrupt(
            {
                "pending_tool_calls": pending_calls,
                "risky_tools": sorted(
                    {
                        tc["name"]
                        for tc in pending_calls
                        if tc["name"] in risky_tools
                    }
                ),
            }
        )

        action = ""
        reason = ""
        if isinstance(decision, dict):
            action = str(decision.get("action", "")).lower().strip()
            reason = str(decision.get("reason", "")).strip()
        elif isinstance(decision, str):
            action = decision.lower().strip()

        if action == "approve":
            return Command(goto="tools")

        # Every rejected tool_call_id MUST receive a matching ToolMessage so
        # Gemini accepts the resumed conversation history.
        suffix = f" Reason: {reason}" if reason else ""
        rejection_messages = [
            ToolMessage(
                content=f"Action cancelled by user before execution.{suffix}",
                name=tc["name"] or "tool",
                tool_call_id=tc["id"],
            )
            for tc in pending_calls
        ]
        return Command(goto="chat_node", update={"messages": rejection_messages})

    return approval_node


def extract_pending_approval_from_state(state: Any) -> dict[str, Any] | None:
    """Inspect a LangGraph StateSnapshot and return pending interrupt payload, if any."""
    if state is None:
        return None
    for task in getattr(state, "tasks", None) or []:
        for intr in getattr(task, "interrupts", None) or []:
            value = getattr(intr, "value", None)
            if isinstance(value, dict) and "pending_tool_calls" in value:
                return value
    return None
