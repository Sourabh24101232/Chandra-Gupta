"""SQLite-persisted Streamlit dev/demo client for Chandra-Gupta (Stage 5)."""

from __future__ import annotations

import streamlit as st

from backend import (
    get_thread_context_info,
    get_thread_messages,
    get_tracing_status,
    list_all_threads,
    new_thread_id,
    remove_thread,
    stream_chat,
)


# ------------------------------ Helpers --------------------------------------
def reset_chat() -> None:
    """Start a fresh unsaved conversation thread."""
    st.session_state["thread_id"] = new_thread_id()
    st.session_state["message_history"] = []


def switch_thread(thread_id: str) -> None:
    """Switch active thread and restore history from SQLite checkpoints."""
    st.session_state["thread_id"] = thread_id
    st.session_state["message_history"] = get_thread_messages(thread_id)


# ------------------------------ Session Setup --------------------------------
st.set_page_config(page_title="Chandra-Gupta", page_icon="💬", layout="centered")

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = new_thread_id()

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

active_thread_id: str = st.session_state["thread_id"]

# Always read saved threads from SQLite so restarts & title updates stay synced.
try:
    saved_threads = list_all_threads()
except Exception as exc:
    saved_threads = []
    st.sidebar.error(f"Could not load saved threads: {exc}")

# ------------------------------ Sidebar --------------------------------------
st.sidebar.title("Chandra-Gupta")
st.sidebar.caption(f"Active: `{active_thread_id[:8]}`")

tracing = get_tracing_status()
if tracing["enabled"]:
    st.sidebar.caption(f"Tracing: ON (`{tracing['project']}`)")
else:
    st.sidebar.caption("Tracing: OFF")

try:
    ctx_info = get_thread_context_info(active_thread_id)
except Exception:
    ctx_info = None

if ctx_info:
    st.sidebar.caption(
        f"Context: ~{ctx_info['estimated_tokens']} tokens · {ctx_info['message_count']} msgs"
    )
    if ctx_info["has_summary"]:
        with st.sidebar.expander("View rolling summary", expanded=False):
            st.markdown(ctx_info["summary"])

if st.sidebar.button("➕ New Chat", use_container_width=True):
    reset_chat()
    st.rerun()

st.sidebar.divider()
st.sidebar.subheader("My Conversations")

if not saved_threads:
    st.sidebar.caption("No saved conversations yet.")

for row in saved_threads:
    tid = row["thread_id"]
    label = row["title"]
    btn_type = "primary" if tid == active_thread_id else "secondary"
    col_open, col_del = st.sidebar.columns([0.82, 0.18])
    with col_open:
        if st.button(
            label,
            key=f"thread-{tid}",
            type=btn_type,
            use_container_width=True,
        ):
            switch_thread(tid)
            st.rerun()
    with col_del:
        if st.button("🗑️", key=f"delete-{tid}", help="Delete conversation"):
            remove_thread(tid)
            if tid == active_thread_id:
                reset_chat()
            st.rerun()

# ------------------------------ Main Chat UI ---------------------------------
st.title("Chandra-Gupta")
st.caption("Stage 7 — Context-Managed Dev/Demo Client (LangGraph + Gemini + LangSmith)")

for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_input = st.chat_input("Ask Chandra-Gupta anything...")

if user_input:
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
