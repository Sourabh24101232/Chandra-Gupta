"""LangGraph workflow definition for Chandra-Gupta (Stage 12: Postgres + LTM)."""

from __future__ import annotations

from collections.abc import Set as AbstractSet
from functools import partial

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from langgraph.store.base import BaseStore

from chandra_gupta.config import settings
from chandra_gupta.hitl import make_approval_node, route_after_chat
from chandra_gupta.memory import (
    format_memories_for_prompt,
    make_remember_node,
    retrieve_user_memories,
)
from chandra_gupta.rag_graph import build_rag_tool
from chandra_gupta.state import ChatState
from chandra_gupta.summarizer import (
    build_prompt_messages,
    make_summarize_node,
    should_summarize,
)
from chandra_gupta.tools import RISKY_TOOLS, get_builtin_tools

SYSTEM_PROMPT = (
    "You are Chandra-Gupta, a concise, accurate AI engineering assistant. "
    "Answer directly for simple greetings or general knowledge you are sure about. "
    "For questions about uploaded documents, indexed web pages, or indexed YouTube videos "
    "in this chat, call `rag_tool` and present its verified answer along with cited sources. "
    "When a user shares a YouTube URL asking for notes or a summary, call `youtube_notes_tool` "
    "and present the full structured Markdown notes clearly. "
    "Use `save_markdown_note` only when the user asks to save notes to disk. "
    "Use `calculator` for exact arithmetic and the web search tool for fresh external facts."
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


def _latest_query(state: ChatState) -> str:
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, HumanMessage) and isinstance(msg.content, str):
            return msg.content
    return ""


def _route_after_remember(state: ChatState) -> str:
    return "summarize_node" if should_summarize(state) else END


def build_graph(
    checkpointer: BaseCheckpointSaver | None = None,
    tools: list[BaseTool] | None = None,
    risky_tools: AbstractSet[str] | None = None,
    store: BaseStore | None = None,
) -> CompiledStateGraph:
    """Build and compile the StateGraph with LTM, HITL, RAG, & summarization."""
    llm = create_llm()
    if tools is not None:
        active_tools = list(tools)
    else:
        active_tools = [*get_builtin_tools(), build_rag_tool(llm)]
    active_risky = RISKY_TOOLS if risky_tools is None else frozenset(risky_tools)

    # Keep unbound `llm` for summarize_node and remember_node so they never emit tool calls.
    llm_with_tools = llm.bind_tools(active_tools) if active_tools else llm

    def chat_node(
        state: ChatState,
        config: RunnableConfig,
    ) -> dict:
        """Read-only LTM personalization + Gemini invocation."""
        sys_prompt = SYSTEM_PROMPT
        if store is not None:
            user_id = str(
                (config or {}).get("configurable", {}).get("user_id", "default-user")
            )
            memories = retrieve_user_memories(
                store, user_id, query=_latest_query(state)
            )
            mem_block = format_memories_for_prompt(memories)
            if mem_block:
                sys_prompt = f"{SYSTEM_PROMPT}\n\n{mem_block}"

        prompt_messages = build_prompt_messages(state, system_prompt=sys_prompt)
        response = llm_with_tools.invoke(prompt_messages, config=config)
        return {"messages": [response]}

    summarize_node = make_summarize_node(llm)
    approval_node = make_approval_node(active_risky)

    graph = StateGraph(ChatState)
    graph.add_node("chat_node", chat_node)
    graph.add_node("summarize_node", summarize_node)
    graph.add_edge(START, "chat_node")

    if store is not None:
        graph.add_node("remember_node", make_remember_node(llm, store=store))
        end_target = "remember_node"
        graph.add_conditional_edges(
            "remember_node",
            _route_after_remember,
            {"summarize_node": "summarize_node", END: END},
        )
    else:
        end_target = "summarize_node"

    def _after_chat(state: ChatState) -> str:
        route = route_after_chat(
            state,
            risky_tools=active_risky,
            should_summarize_fn=(
                (lambda _s: False) if store is not None else should_summarize
            ),
        )
        if route == END and store is not None:
            return "remember_node"
        return route

    route_map = {"summarize_node": "summarize_node", END: END}
    if store is not None:
        route_map["remember_node"] = "remember_node"
    if active_tools:
        graph.add_node("tools", ToolNode(active_tools))
        graph.add_node("approval_node", approval_node)
        graph.add_edge("tools", "chat_node")
        route_map["tools"] = "tools"
        route_map["approval_node"] = "approval_node"

    graph.add_conditional_edges("chat_node", _after_chat, route_map)
    graph.add_edge("summarize_node", END)

    active_checkpointer = checkpointer if checkpointer is not None else InMemorySaver()
    return graph.compile(checkpointer=active_checkpointer, store=store)
