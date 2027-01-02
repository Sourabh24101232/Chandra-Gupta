"""LangGraph workflow definition for Chandra-Gupta (Stage 8: ReAct tools)."""

from __future__ import annotations

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode

from chandra_gupta.config import settings
from chandra_gupta.state import ChatState
from chandra_gupta.summarizer import (
    build_prompt_messages,
    make_summarize_node,
    should_summarize,
)
from chandra_gupta.tools import get_builtin_tools

SYSTEM_PROMPT = (
    "You are Chandra-Gupta, a concise, accurate AI engineering assistant. "
    "Answer directly when you already know the answer. "
    "Use the calculator tool for exact arithmetic and the web search tool "
    "only for up-to-date or external facts."
)


def create_llm() -> ChatGoogleGenerativeAI:
    """Create the configured Google Gemini chat model."""
    if not settings.google_api_key:
        raise ValueError(
            "GOOGLE_API_KEY is missing. Add it to Chandra-Gupta/.env before chatting."
        )

    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.google_api_key,
    )


def _route_after_chat(state: ChatState) -> str:
    messages = state.get("messages", [])
    if messages and getattr(messages[-1], "tool_calls", None):
        return "tools"
    if should_summarize(state):
        return "summarize_node"
    return END


def build_graph(
    checkpointer: BaseCheckpointSaver | None = None,
    tools: list[BaseTool] | None = None,
) -> CompiledStateGraph:
    """Build and compile the ReAct StateGraph with rolling summarization.

    Flow:
        START -> chat_node -> (tools -> chat_node | summarize_node -> END | END)
    """
    llm = create_llm()
    active_tools = list(tools) if tools is not None else get_builtin_tools()
    # Keep unbound `llm` for summarize_node so it never emits tool calls.
    llm_with_tools = llm.bind_tools(active_tools) if active_tools else llm

    def chat_node(state: ChatState, config: RunnableConfig) -> dict:
        """Invoke Gemini on system prompt + rolling summary + recent history."""
        prompt_messages = build_prompt_messages(state, system_prompt=SYSTEM_PROMPT)
        response = llm_with_tools.invoke(prompt_messages, config=config)
        return {"messages": [response]}

    summarize_node = make_summarize_node(llm)

    graph = StateGraph(ChatState)
    graph.add_node("chat_node", chat_node)
    graph.add_node("summarize_node", summarize_node)
    graph.add_edge(START, "chat_node")

    route_map = {"summarize_node": "summarize_node", END: END}
    if active_tools:
        graph.add_node("tools", ToolNode(active_tools))
        graph.add_edge("tools", "chat_node")
        route_map["tools"] = "tools"

    graph.add_conditional_edges("chat_node", _route_after_chat, route_map)
    graph.add_edge("summarize_node", END)

    active_checkpointer = checkpointer if checkpointer is not None else InMemorySaver()
    return graph.compile(checkpointer=active_checkpointer)
