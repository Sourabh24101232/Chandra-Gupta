"""Built-in LangGraph tools for Chandra-Gupta (Stage 8)."""

from __future__ import annotations

from typing import Literal

from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import BaseTool, tool
from langchain_tavily import TavilySearch

from chandra_gupta.config import settings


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
    return [calculator, build_web_search_tool()]
