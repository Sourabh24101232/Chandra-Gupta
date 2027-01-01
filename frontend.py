"""Minimal Streamlit dev/demo client for Chandra-Gupta (Stage 2)."""

from __future__ import annotations

import uuid

import streamlit as st

from backend import invoke_chat

st.set_page_config(page_title="Chandra-Gupta", page_icon="💬", layout="centered")
st.title("Chandra-Gupta")
st.caption("Stage 2 — Minimal Dev/Demo Client (LangGraph + Google Gemini)")

# Initialize per-session state so history and thread_id survive Streamlit reruns.
if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = str(uuid.uuid4())

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

# Render prior conversation messages.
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
            with st.spinner("Thinking..."):
                reply = invoke_chat(
                    user_input,
                    thread_id=st.session_state["thread_id"],
                )
        except Exception as exc:
            st.error(f"Could not get a response: {exc}")
        else:
            st.markdown(reply)
            st.session_state["message_history"].append(
                {"role": "assistant", "content": reply}
            )
