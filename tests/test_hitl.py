from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from chandra_gupta.agent.hitl import (
    extract_pending_tool_calls,
    make_approval_node,
    route_after_chat,
)
from chandra_gupta.core.state import ChatState


def test_route_after_chat_branches():
    never_summarize = lambda _s: False  # noqa: E731
    risky = {"save_markdown_note"}

    assert route_after_chat({"messages": [AIMessage(content="hi")]}, risky, never_summarize) == END

    safe_msg = AIMessage(content="", tool_calls=[{"id": "1", "name": "calculator", "args": {}}])
    assert route_after_chat({"messages": [safe_msg]}, risky, never_summarize) == "tools"

    risky_msg = AIMessage(content="", tool_calls=[{"id": "2", "name": "save_markdown_note", "args": {}}])
    assert route_after_chat({"messages": [risky_msg]}, risky, never_summarize) == "approval_node"


def test_approval_node_reject_emits_matching_tool_messages():
    risky_msg = AIMessage(
        content="",
        tool_calls=[
            {"id": "call_a", "name": "save_markdown_note", "args": {"filename": "a.md"}},
            {"id": "call_b", "name": "calculator", "args": {"a": 1}},
        ],
    )
    assert len(extract_pending_tool_calls(risky_msg)) == 2

    graph = StateGraph(ChatState)
    graph.add_node("approval_node", make_approval_node({"save_markdown_note"}))
    graph.add_node("tools", lambda _s: {})
    graph.add_node("chat_node", lambda _s: {})
    graph.add_edge(START, "approval_node")
    graph.add_edge("tools", END)
    graph.add_edge("chat_node", END)
    app = graph.compile(checkpointer=InMemorySaver())

    cfg = {"configurable": {"thread_id": "hitl-test"}}
    app.invoke({"messages": [HumanMessage(content="save"), risky_msg]}, config=cfg)
    state = app.get_state(cfg)
    assert state.tasks and state.tasks[0].interrupts

    resumed = app.invoke(Command(resume={"action": "reject", "reason": "not now"}), config=cfg)
    tool_msgs = [m for m in resumed["messages"] if isinstance(m, ToolMessage)]
    assert {m.tool_call_id for m in tool_msgs} == {"call_a", "call_b"}
    assert all("not now" in m.content for m in tool_msgs)
