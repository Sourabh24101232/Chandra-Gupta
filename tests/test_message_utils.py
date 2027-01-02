from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from chandra_gupta.core.message_utils import (
    extract_text,
    format_messages_for_ui,
    make_thread_title,
)


def test_extract_text_variants():
    assert extract_text("hello") == "hello"
    assert extract_text([{"type": "text", "text": "a"}, "b"]) == "ab"
    assert extract_text([{"type": "image_url", "url": "x"}, {"type": "text", "text": "ok"}]) == "ok"
    assert extract_text(None) == ""


def test_format_messages_for_ui_filters_internal_messages():
    messages = [
        SystemMessage(content="sys"),
        HumanMessage(content="Hi"),
        AIMessage(content="", tool_calls=[{"id": "1", "name": "calculator", "args": {}}]),
        ToolMessage(content='{"result": 4}', tool_call_id="1", name="calculator"),
        AIMessage(content=[{"type": "text", "text": "Answer is 4."}]),
    ]
    assert format_messages_for_ui(messages) == [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Answer is 4."},
    ]


def test_make_thread_title():
    assert make_thread_title("   ") == "New chat"
    assert make_thread_title("Short   title") == "Short title"
    long_title = make_thread_title("A" * 50, max_len=20)
    assert len(long_title) <= 20
    assert long_title.endswith("...")
