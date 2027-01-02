"""Advanced RAG Streamlit dev/demo client for Chandra-Gupta (Stage 9)."""

from __future__ import annotations

import streamlit as st

from backend import (
    generate_youtube_notes,
    get_mcp_status,
    get_memories,
    get_pending_approval,
    get_persistence_status,
    get_thread_context_info,
    get_thread_documents,
    get_thread_messages,
    get_tools_summary,
    get_tracing_status,
    ingest_uploaded_file,
    ingest_web_url,
    list_all_threads,
    new_thread_id,
    remove_memory,
    remove_thread,
    resume_approval_events,
    stream_chat_events,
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


def render_rag_meta(meta: dict) -> None:
    """Render compact CRAG + Self-RAG verification details."""
    with st.expander("RAG Verification Details", expanded=False):
        st.markdown(
            f"**CRAG Verdict:** `{meta.get('verdict', 'unknown')}` · "
            f"**Web Fallback:** `{'Yes' if meta.get('used_web_fallback') else 'No'}` · "
            f"**Grounding (IsSup):** `{meta.get('grounding', 'n/a')}` · "
            f"**Useful (IsUse):** `{meta.get('useful', 'n/a')}`"
        )
        sources = meta.get("sources") or []
        if sources:
            st.markdown("**Sources:**")
            for src in sources:
                page = f" (p. {src['page']})" if "page" in src else ""
                st.markdown(
                    f"- `{src.get('source_type', 'doc').upper()}` — `{src.get('source', '')}`{page}"
                )
        notes = meta.get("trace_notes") or []
        if notes:
            st.caption(" · ".join(notes))


# ------------------------------ Session Setup --------------------------------
st.set_page_config(page_title="Chandra-Gupta", page_icon="💬", layout="centered")

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = new_thread_id()

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "indexed_keys" not in st.session_state:
    st.session_state["indexed_keys"] = set()

if "latest_yt_notes" not in st.session_state:
    st.session_state["latest_yt_notes"] = None

active_thread_id: str = st.session_state["thread_id"]

try:
    saved_threads = list_all_threads()
except Exception as exc:
    saved_threads = []
    st.sidebar.error(f"Could not load saved threads: {exc}")

# ------------------------------ Sidebar --------------------------------------
st.sidebar.title("Chandra-Gupta")
st.sidebar.caption(f"Active: `{active_thread_id[:8]}`")

active_user_id: str = st.sidebar.text_input(
    "User Profile",
    value="default-user",
    key="user-profile-id",
    help="Cross-thread long-term memories are isolated per user ID.",
).strip() or "default-user"

pg_status = get_persistence_status()
db_label = "Postgres" if pg_status["backend"] == "postgres" else "SQLite"
ltm_label = "ON" if pg_status["ltm_enabled"] else "OFF"
st.sidebar.caption(f"DB: `{db_label}` · LTM: `{ltm_label}`")
if pg_status["error"]:
    st.sidebar.warning(pg_status["error"])

if pg_status["ltm_enabled"]:
    try:
        user_memories = get_memories(active_user_id)
    except Exception:
        user_memories = []
    with st.sidebar.expander(f"Saved Memories ({len(user_memories)})", expanded=False):
        if not user_memories:
            st.caption("No long-term memories saved for this user yet.")
        for mem in user_memories:
            m_col, d_col = st.columns([0.82, 0.18])
            with m_col:
                st.markdown(f"- {mem['text']}")
            with d_col:
                if st.button("🗑️", key=f"mem-del-{mem['id']}", help="Delete memory"):
                    remove_memory(active_user_id, mem["id"])
                    st.rerun()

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

try:
    tools_info = get_tools_summary()
    mcp_statuses = get_mcp_status()
except Exception:
    tools_info = []
    mcp_statuses = []

if tools_info or mcp_statuses:
    with st.sidebar.expander("Connected Tools & MCP", expanded=False):
        if mcp_statuses:
            st.caption("MCP Servers:")
            for srv in mcp_statuses:
                icon = "🟢" if srv["status"] == "connected" else "🔴"
                extra = (
                    f" ({len(srv['tool_names'])} tools)"
                    if srv["status"] == "connected"
                    else f" — {srv['error']}"
                )
                st.markdown(f"- {icon} `{srv['server']}` ({srv['transport']}){extra}")
        for tool_meta in tools_info:
            src_tag = f"`{tool_meta.get('source', 'builtin')}`"
            badge = " ⚠️ *(approval required)*" if tool_meta.get("requires_approval") else ""
            st.markdown(
                f"- **`{tool_meta['name']}`** {src_tag}{badge}: {tool_meta['description']}"
            )

if st.sidebar.button("➕ New Chat", use_container_width=True):
    reset_chat()
    st.rerun()

# ------------------------------ Knowledge Base -------------------------------
st.sidebar.divider()
st.sidebar.subheader("Knowledge Base (RAG)")

uploaded = st.sidebar.file_uploader(
    "Upload document",
    type=["pdf", "txt", "md", "docx"],
    key=f"uploader-{active_thread_id}",
)
if uploaded is not None:
    dedup_key = f"{active_thread_id}:{uploaded.name}:{uploaded.size}"
    if dedup_key not in st.session_state["indexed_keys"]:
        with st.sidebar.status(f"Indexing `{uploaded.name}` …", expanded=True) as box:
            try:
                summary = ingest_uploaded_file(
                    uploaded.getvalue(),
                    filename=uploaded.name,
                    thread_id=active_thread_id,
                )
            except Exception as exc:
                box.update(label="Indexing failed", state="error", expanded=True)
                st.sidebar.error(str(exc))
            else:
                st.session_state["indexed_keys"].add(dedup_key)
                box.update(
                    label=f"✅ Indexed {summary['chunk_count']} chunks",
                    state="complete",
                    expanded=False,
                )

with st.sidebar.form(key=f"url-form-{active_thread_id}", clear_on_submit=True):
    url_input = st.text_input("Add Web URL", placeholder="https://example.com/docs")
    add_url = st.form_submit_button("Add URL", use_container_width=True)
    if add_url and url_input.strip():
        with st.status("Fetching & indexing URL …", expanded=True) as box:
            try:
                summary = ingest_web_url(url_input.strip(), thread_id=active_thread_id)
            except Exception as exc:
                box.update(label="URL ingestion failed", state="error", expanded=True)
                st.error(str(exc))
            else:
                box.update(
                    label=f"✅ Indexed {summary['chunk_count']} chunks",
                    state="complete",
                    expanded=False,
                )

try:
    thread_docs = get_thread_documents(active_thread_id)
except Exception:
    thread_docs = []

if thread_docs:
    for doc in thread_docs:
        st.sidebar.caption(
            f"`{doc['source_type'].upper()}` {doc['source_name']} ({doc['chunk_count']} chunks)"
        )
else:
    st.sidebar.caption("No documents indexed for this chat.")

# ------------------------------ YouTube Notes --------------------------------
st.sidebar.divider()
st.sidebar.subheader("YouTube Notes")

with st.sidebar.form(key=f"yt-form-{active_thread_id}", clear_on_submit=True):
    yt_url = st.text_input("YouTube URL", placeholder="https://youtu.be/...")
    yt_style = st.selectbox(
        "Note style",
        options=["detailed", "exam_prep", "executive"],
        index=0,
    )
    yt_index = st.checkbox("Index for Follow-up Q&A", value=True)
    gen_yt = st.form_submit_button("Generate Notes", use_container_width=True)
    if gen_yt and yt_url.strip():
        with st.status("Fetching transcript & generating notes …", expanded=True) as box:
            try:
                notes_res = generate_youtube_notes(
                    yt_url.strip(),
                    thread_id=active_thread_id,
                    index_for_qa=yt_index,
                    style=yt_style,
                )
            except Exception as exc:
                box.update(label="YouTube notes failed", state="error", expanded=True)
                st.error(str(exc))
            else:
                st.session_state["latest_yt_notes"] = notes_res
                st.session_state["message_history"].append(
                    {"role": "assistant", "content": notes_res["notes_markdown"]}
                )
                extra = (
                    f" · Indexed {notes_res['indexed_chunks']} chunks"
                    if notes_res["indexed_for_qa"]
                    else ""
                )
                box.update(
                    label=f"✅ Notes ready ({notes_res['duration_label']}{extra})",
                    state="complete",
                    expanded=False,
                )

if st.session_state.get("latest_yt_notes"):
    yt_data = st.session_state["latest_yt_notes"]
    st.sidebar.download_button(
        label=f"⬇️ Download {yt_data['video_id']}_notes.md",
        data=yt_data["notes_markdown"],
        file_name=f"{yt_data['video_id']}_notes.md",
        mime="text/markdown",
        use_container_width=True,
    )

# ------------------------------ Conversations --------------------------------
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
st.caption("Stage 13 — MCP + Async Backend Dev/Demo Client")

for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("rag_meta"):
            render_rag_meta(message["rag_meta"])


def _run_event_stream(event_iter) -> None:
    """Render live tool status, RAG details, and tokens from a backend event stream."""
    with st.chat_message("assistant"):
        status_holder: dict = {"box": None, "rag_meta": None, "approval": None}

        def token_generator():
            for event_type, value in event_iter:
                if event_type == "tool_start":
                    label = f"🔧 Using `{value}` …"
                    if status_holder["box"] is None:
                        status_holder["box"] = st.status(label, expanded=True)
                    else:
                        status_holder["box"].update(
                            label=label, state="running", expanded=True
                        )
                elif event_type == "tool_end":
                    if status_holder["box"] is not None:
                        status_holder["box"].write(f"Finished `{value}`")
                elif event_type == "rag_meta":
                    status_holder["rag_meta"] = value
                elif event_type == "approval_required":
                    status_holder["approval"] = value
                elif event_type == "token":
                    yield value

        try:
            reply = st.write_stream(token_generator())
        except Exception as exc:
            if status_holder["box"] is not None:
                status_holder["box"].update(
                    label="Tool execution failed", state="error", expanded=False
                )
            st.error(f"Could not stream a response: {exc}")
        else:
            if status_holder["box"] is not None:
                status_holder["box"].update(
                    label="✅ Tool finished", state="complete", expanded=False
                )
            if status_holder["rag_meta"] is not None:
                render_rag_meta(status_holder["rag_meta"])
            reply_text = reply if isinstance(reply, str) else "".join(reply)
            if reply_text:
                entry = {"role": "assistant", "content": reply_text}
                if status_holder["rag_meta"] is not None:
                    entry["rag_meta"] = status_holder["rag_meta"]
                st.session_state["message_history"].append(entry)
            if status_holder["approval"] is not None:
                st.rerun()


try:
    pending_approval = get_pending_approval(active_thread_id)
except Exception:
    pending_approval = None

if pending_approval is not None:
    st.warning("⏸️ **Approval Required** — This action is paused before execution.")
    for tc in pending_approval.get("pending_tool_calls", []):
        st.markdown(f"**Tool:** `{tc.get('name', 'unknown')}`")
        st.json(tc.get("args", {}))

    reject_reason = st.text_input(
        "Optional reason if rejecting",
        key=f"hitl-reason-{active_thread_id}",
        placeholder="e.g., Change filename or skip saving",
    )
    col_approve, col_reject = st.columns(2)
    with col_approve:
        if st.button("✅ Approve & Run", type="primary", use_container_width=True):
            _run_event_stream(
                resume_approval_events(
                    active_thread_id, action="approve", user_id=active_user_id
                )
            )
            st.rerun()
    with col_reject:
        if st.button("❌ Reject", type="secondary", use_container_width=True):
            _run_event_stream(
                resume_approval_events(
                    active_thread_id,
                    action="reject",
                    reason=reject_reason,
                    user_id=active_user_id,
                )
            )
            st.rerun()
else:
    user_input = st.chat_input("Ask Chandra-Gupta anything...")

    if user_input:
        st.session_state["message_history"].append(
            {"role": "user", "content": user_input}
        )
        with st.chat_message("user"):
            st.markdown(user_input)

        _run_event_stream(
            stream_chat_events(
                user_input, thread_id=active_thread_id, user_id=active_user_id
            )
        )
