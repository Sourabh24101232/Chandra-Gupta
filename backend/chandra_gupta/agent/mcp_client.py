"""MCP multi-server loader with per-server fault isolation (Stage 13)."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any

from langchain_core.tools import BaseTool

from chandra_gupta.core.async_runner import run_async
from chandra_gupta.core.config import BACKEND_ROOT, settings


def build_mcp_server_configs() -> dict[str, dict[str, Any]]:
    """Build MCP server connection configs using portable paths and botenv Python."""
    math_server_path = BACKEND_ROOT / "mcp_servers" / "math_server.py"
    servers: dict[str, dict[str, Any]] = {}

    if math_server_path.exists():
        servers["math"] = {
            "transport": "stdio",
            "command": sys.executable,
            "args": [str(math_server_path)],
        }

    if settings.mcp_expense_url:
        servers["expense"] = {
            "transport": "streamable_http",
            "url": settings.mcp_expense_url,
        }

    return servers


async def load_mcp_tools_async(
    timeout_sec: float = 15.0,
) -> tuple[list[BaseTool], list[dict[str, Any]]]:
    """Load tools from each configured MCP server independently.

    Returns `(loaded_tools, server_statuses)` so a single offline remote server
    never breaks healthy local MCP servers or the core agent.
    """
    server_configs = build_mcp_server_configs()
    if not server_configs:
        return [], []

    try:
        from langchain_mcp_adapters.client import MultiServerMCPClient
    except ImportError as exc:
        return [], [
            {
                "server": "mcp",
                "transport": "n/a",
                "status": "error",
                "tool_names": [],
                "error": f"langchain-mcp-adapters not installed: {exc}",
            }
        ]

    all_tools: list[BaseTool] = []
    statuses: list[dict[str, Any]] = []

    for server_name, cfg in server_configs.items():
        transport = str(cfg.get("transport", "unknown"))
        try:
            client = MultiServerMCPClient({server_name: cfg})
            tools = await asyncio.wait_for(client.get_tools(), timeout=timeout_sec)
            for t in tools:
                # Tag origin cleanly for UI / API /tools summary.
                meta = dict(getattr(t, "metadata", None) or {})
                meta["mcp_server"] = server_name
                t.metadata = meta
            all_tools.extend(tools)
            statuses.append(
                {
                    "server": server_name,
                    "transport": transport,
                    "status": "connected",
                    "tool_names": [t.name for t in tools],
                    "error": "",
                }
            )
        except Exception as exc:
            statuses.append(
                {
                    "server": server_name,
                    "transport": transport,
                    "status": "error",
                    "tool_names": [],
                    "error": str(exc),
                }
            )

    return all_tools, statuses


def load_mcp_tools(
    timeout_sec: float = 20.0,
) -> tuple[list[BaseTool], list[dict[str, Any]]]:
    """Synchronous wrapper around `load_mcp_tools_async` for Streamlit/CLI."""
    return run_async(load_mcp_tools_async(timeout_sec=timeout_sec))
