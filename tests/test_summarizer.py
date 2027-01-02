from dataclasses import replace

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import chandra_gupta.agent.summarizer as summarizer


def test_estimate_tokens():
    assert summarizer.estimate_tokens([]) == 0
    assert summarizer.estimate_tokens([HumanMessage(content="a" * 40)]) == 10


def test_select_safe_cut_index_never_splits_tool_pair():
    messages = [
        HumanMessage(content="q1"),
        AIMessage(content="a1"),
        HumanMessage(content="calc please"),
        AIMessage(
            content="",
            tool_calls=[{"id": "tc1", "name": "calculator", "args": {"a": 1}}],
        ),
        ToolMessage(content='{"result": 2}', tool_call_id="tc1", name="calculator"),
        AIMessage(content="The result is 2."),
    ]
    # Naive cut at len-2=4 would land on ToolMessage; safe cut walks back to owning AIMessage (index 3).
    assert summarizer.select_safe_cut_index(messages, keep_recent=2) == 3
    assert summarizer.select_safe_cut_index(messages, keep_recent=6) == 0


def test_should_summarize_thresholds(monkeypatch):
    tight = replace(
        summarizer.settings,
        summary_trigger_messages=4,
        summary_trigger_tokens=1000,
        keep_recent_messages=2,
    )
    monkeypatch.setattr(summarizer, "settings", tight)

    short_state = {"messages": [HumanMessage(content="hi"), AIMessage(content="yo")]}
    assert summarizer.should_summarize(short_state) is False

    long_state = {
        "messages": [
            HumanMessage(content="1"),
            AIMessage(content="2"),
            HumanMessage(content="3"),
            AIMessage(content="4"),
            HumanMessage(content="5"),
        ]
    }
    assert summarizer.should_summarize(long_state) is True
