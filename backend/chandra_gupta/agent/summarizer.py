"""Rolling conversation summarization and safe message trimming (Stage 7)."""

from __future__ import annotations

from collections.abc import Sequence

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig

from chandra_gupta.core.config import settings
from chandra_gupta.core.message_utils import extract_text
from chandra_gupta.core.state import ChatState


def estimate_tokens(messages: Sequence[BaseMessage]) -> int:
    """Estimate token count with a lightweight char-based heuristic (~4 chars/token)."""
    total_chars = sum(len(extract_text(msg.content)) for msg in messages)
    return max(1, total_chars // 4) if messages else 0


def select_safe_cut_index(
    messages: Sequence[BaseMessage],
    keep_recent: int,
) -> int:
    """Return index separating old messages to summarize from recent tail messages.

    Never splits an AIMessage containing `tool_calls` from its following
    ToolMessage responses so Gemini always receives valid conversation history.
    Returns 0 when history is too short to trim safely.
    """
    if keep_recent < 0:
        keep_recent = 0
    if len(messages) <= keep_recent:
        return 0

    cut = len(messages) - keep_recent

    # Walk backward if `cut` lands inside a ToolMessage block.
    while cut > 0 and isinstance(messages[cut], ToolMessage):
        cut -= 1

    # Also include the owning AIMessage(tool_calls=...) in the kept tail.
    if (
        cut > 0
        and isinstance(messages[cut - 1], AIMessage)
        and getattr(messages[cut - 1], "tool_calls", None)
    ):
        cut -= 1

    return cut


def build_prompt_messages(
    state: ChatState,
    system_prompt: str = "",
) -> list[BaseMessage]:
    """Assemble prompt messages with optional system prompt and rolling summary."""
    prompt: list[BaseMessage] = []
    if system_prompt:
        prompt.append(SystemMessage(content=system_prompt))

    summary = (state.get("summary") or "").strip()
    if summary:
        prompt.append(
            SystemMessage(
                content=(
                    "Summary of earlier conversation (use for continuity):\n"
                    f"{summary}"
                )
            )
        )

    prompt.extend(state.get("messages", []))
    return prompt


def should_summarize(state: ChatState) -> bool:
    """Return True when history exceeds message/token budget and can be cut safely."""
    messages = state.get("messages", [])
    over_budget = (
        len(messages) > settings.summary_trigger_messages
        or estimate_tokens(messages) > settings.summary_trigger_tokens
    )
    if not over_budget:
        return False
    return select_safe_cut_index(messages, settings.keep_recent_messages) > 0


def _format_transcript(messages: Sequence[BaseMessage]) -> str:
    """Render messages into compact labeled lines for the summarizer LLM."""
    lines: list[str] = []
    for msg in messages:
        text = extract_text(msg.content).strip()
        if not text:
            continue
        if isinstance(msg, HumanMessage):
            role = "User"
        elif isinstance(msg, AIMessage):
            role = "Assistant"
        elif isinstance(msg, ToolMessage):
            role = f"Tool({getattr(msg, 'name', 'tool')})"
        else:
            role = "System"
        lines.append(f"{role}: {text}")
    return "\n".join(lines)


def make_summarize_node(llm):
    """Create a LangGraph node that compresses old turns into a rolling summary."""

    def summarize_node(state: ChatState, config: RunnableConfig) -> dict:
        messages = state.get("messages", [])
        cut = select_safe_cut_index(messages, settings.keep_recent_messages)
        if cut <= 0:
            return {}

        old_messages = messages[:cut]
        transcript = _format_transcript(old_messages)
        existing_summary = (state.get("summary") or "").strip()

        if existing_summary:
            instruction = (
                "Update the existing conversation summary with the new messages below.\n"
                "Keep concrete facts, names, preferences, decisions, constraints, and open "
                "questions. Be concise and factual.\n\n"
                f"Existing summary:\n{existing_summary}\n\n"
                f"New messages to fold in:\n{transcript}"
            )
        else:
            instruction = (
                "Summarize the conversation messages below concisely and factually.\n"
                "Keep concrete facts, names, preferences, decisions, constraints, and open "
                "questions.\n\n"
                f"Messages:\n{transcript}"
            )

        summary_response = llm.invoke(
            [HumanMessage(content=instruction)],
            config=config,
        )
        updated_summary = extract_text(summary_response.content).strip()

        removals = [
            RemoveMessage(id=msg.id)
            for msg in old_messages
            if getattr(msg, "id", None)
        ]
        return {"summary": updated_summary, "messages": removals}

    return summarize_node
