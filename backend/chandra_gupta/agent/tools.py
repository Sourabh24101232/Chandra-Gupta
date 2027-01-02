"""Built-in LangGraph tools and HITL risk policy for Chandra-Gupta (Stage 11)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import BaseTool, tool
from langchain_tavily import TavilySearch

from chandra_gupta.core.config import settings

# Centralized policy: any tool listed here pauses for HITL approval before running.
RISKY_TOOLS: frozenset[str] = frozenset({"save_markdown_note"})


@tool
def calculator(
    first_num: float,
    second_num: float,
    operation: Literal["add", "sub", "mul", "div"],
) -> dict:
    """Perform an arithmetic operation on two numbers.

    Supported operations: add, sub, mul, div.
    """
    if operation == "add":
        result = first_num + second_num
    elif operation == "sub":
        result = first_num - second_num
    elif operation == "mul":
        result = first_num * second_num
    elif operation == "div":
        if second_num == 0:
            return {"error": "Division by zero is not allowed."}
        result = first_num / second_num
    else:
        return {"error": f"Unsupported operation '{operation}'."}

    return {
        "first_num": first_num,
        "second_num": second_num,
        "operation": operation,
        "result": result,
    }


@tool
def save_markdown_note(filename: str, content: str) -> dict:
    """Save Markdown notes to disk inside the app's `data/notes/` folder.

    This is a side-effecting tool protected by human-in-the-loop approval.
    Path traversal attempts are stripped to the base filename with `.md`.
    """
    raw_name = Path((filename or "note.md").replace("\\", "/")).name
    if not raw_name or raw_name in {".", ".."}:
        raw_name = "note.md"
    if not raw_name.lower().endswith(".md"):
        raw_name = f"{raw_name}.md"

    settings.ensure_directories()
    target = (settings.notes_dir / raw_name).resolve()
    notes_root = settings.notes_dir.resolve()
    if notes_root not in target.parents:
        raise ValueError("Invalid target path outside data/notes/.")

    target.write_text(content, encoding="utf-8")
    return {
        "filename": raw_name,
        "saved_path": str(target),
        "bytes_written": len(content.encode("utf-8")),
    }


def get_search_backend_name() -> str:
    """Return the active web search backend label without exposing secrets."""
    return "tavily" if settings.tavily_api_key else "duckduckgo (fallback)"


def build_web_search_tool() -> BaseTool:
    """Use Tavily when TAVILY_API_KEY is set; fall back to keyless DuckDuckGo."""
    if settings.tavily_api_key:
        return TavilySearch(
            max_results=5,
            tavily_api_key=settings.tavily_api_key,
        )
    return DuckDuckGoSearchRun(name="web_search")


def get_builtin_tools() -> list[BaseTool]:
    """Return the active built-in tools bound to the agent."""
    return [calculator, build_web_search_tool(), save_markdown_note]
