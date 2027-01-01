"""LangGraph workflow definition for Chandra-Gupta (Stage 1: core engine)."""

from __future__ import annotations

from langchain_core.runnables import RunnableConfig
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from chandra_gupta.config import settings
from chandra_gupta.state import ChatState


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


def build_graph(
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    """Build and compile the core StateGraph with an injectable checkpointer.

    Flow: START -> chat_node -> END
    """
    llm = create_llm()

    def chat_node(state: ChatState, config: RunnableConfig) -> dict:
        """Invoke Gemini on the conversation history for this thread."""
        response = llm.invoke(state["messages"], config=config)
        return {"messages": [response]}

    graph = StateGraph(ChatState)
    graph.add_node("chat_node", chat_node)
    graph.add_edge(START, "chat_node")
    graph.add_edge("chat_node", END)

    active_checkpointer = checkpointer if checkpointer is not None else InMemorySaver()
    return graph.compile(checkpointer=active_checkpointer)
