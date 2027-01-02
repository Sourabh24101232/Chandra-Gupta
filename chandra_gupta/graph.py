"""LangGraph workflow definition for Chandra-Gupta (Stage 7: rolling summary)."""

from __future__ import annotations

from langchain_core.runnables import RunnableConfig
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from chandra_gupta.config import settings
from chandra_gupta.state import ChatState
from chandra_gupta.summarizer import (
    build_prompt_messages,
    make_summarize_node,
    should_summarize,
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
    return "summarize_node" if should_summarize(state) else END


def build_graph(
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    """Build and compile the StateGraph with rolling summarization.

    Flow: START -> chat_node -> (summarize_node -> END | END)
    """
    llm = create_llm()

    def chat_node(state: ChatState, config: RunnableConfig) -> dict:
        """Invoke Gemini on the rolling summary + recent conversation history."""
        prompt_messages = build_prompt_messages(state)
        response = llm.invoke(prompt_messages, config=config)
        return {"messages": [response]}

    summarize_node = make_summarize_node(llm)

    graph = StateGraph(ChatState)
    graph.add_node("chat_node", chat_node)
    graph.add_node("summarize_node", summarize_node)
    graph.add_edge(START, "chat_node")
    graph.add_conditional_edges(
        "chat_node",
        _route_after_chat,
        {"summarize_node": "summarize_node", END: END},
    )
    graph.add_edge("summarize_node", END)

    active_checkpointer = checkpointer if checkpointer is not None else InMemorySaver()
    return graph.compile(checkpointer=active_checkpointer)
