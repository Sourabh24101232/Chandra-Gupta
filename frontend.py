"""Multi-thread Streamlit dev/demo client for Chandra-Gupta (Stage 4)."""

from __future__ import annotations

import streamlit as st

from backend import get_thread_messages, new_thread_id, stream_chat
from chandra_gupta.message_utils import make_thread_title


# ------------------------------ Helpers --------------------------------------
def register_thread(thread_id: str) -> None:
    """Ensure `thread_id` is tracked once in session state."""
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)
    st.session_state["thread_titles"].setdefault(thread_id, "New chat")


def reset_chat() -> None:
    """Start a fresh empty conversation thread."""
    tid = new_thread_id()
    st.session_state["thread_id"] = tid
    register_thread(tid)
    st.session_state["message_history"] = []


def switch_thread(thread_id: str) -> None:
    """Switch active thread and restore history from LangGraph state."""
    st.session_state["thread_id"] = thread_id
    st.session_state["message_history"] = get_thread_messages(thread_id)


# ------------------------------ Session Setup --------------------------------
st.set_page_config(page_title="Chandra-Gupta", page_icon="💬", layout="centered")

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = new_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = []

if "thread_titles" not in st.session_state:
    st.session_state["thread_titles"] = {}

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

active_thread_id: str = st.session_state["thread_id"]
register_thread(active_thread_id)

# ------------------------------ Sidebar --------------------------------------
st.sidebar.title("Chandra-Gupta")
st.sidebar.caption(f"Active: `{active_thread_id[:8]}`")

if st.sidebar.button("➕ New Chat", use_container_width=True):
    reset_chat()
    st.rerun()

st.sidebar.divider()
st.sidebar.subheader("My Conversations")

for tid in st.session_state["chat_threads"][::-1]:
    label = st.session_state["thread_titles"].get(tid, "New chat")
    btn_type = "primary" if tid == active_thread_id else "secondary"
    if st.sidebar.button(
        label,
        key=f"thread-{tid}",
        type=btn_type,
        use_container_width=True,
    ):
        switch_thread(tid)
        st.rerun()

# ------------------------------ Main Chat UI ---------------------------------
st.title("Chandra-Gupta")
st.caption("Stage 4 — Multi-Thread Dev/Demo Client (LangGraph + Google Gemini)")

for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_input = st.chat_input("Ask Chandra-Gupta anything...")

if user_input:
    if not st.session_state["message_history"]:
        st.session_state["thread_titles"][active_thread_id] = make_thread_title(
            user_input
        )

    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        try:
            reply = st.write_stream(
                stream_chat(user_input, thread_id=active_thread_id)
            )
        except Exception as exc:
            st.error(f"Could not stream a response: {exc}")
        else:
            reply_text = reply if isinstance(reply, str) else "".join(reply)
            if reply_text:
                st.session_state["message_history"].append(
                    {"role": "assistant", "content": reply_text}
                )
