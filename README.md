# Chandra-Gupta

A modular AI chatbot built from scratch with **LangGraph**, **Google Gemini (`langchain-google-genai`)**, **Streamlit**, **SQLite**, **Hybrid RAG (BM25 + FAISS)**, **Human-in-the-Loop Approval**, **LangSmith**, **Tools**, and **MCP**.

Designed for clean, readable code — each capability lives in its own focused module rather than duplicated scripts.

> **Status:** Early setup (Stage 0 complete) — features are being built incrementally stage by stage.

---

## Features 

- [ ] **Core LangGraph Agent** — stateful chat graph powered by Google Gemini (`ChatGoogleGenerativeAI`)
- [ ] **Streamlit UI** — clean chat interface with Markdown rendering and conversation sidebar
- [ ] **Token Streaming** — real-time streaming via `stream_mode="messages"` and `st.write_stream`
- [ ] **Multi-Thread & Resume Chat** — start new chats, switch conversations, and resume full state by `thread_id`
- [ ] **SQLite Persistence** — durable LangGraph checkpoints plus readable thread titles & metadata
- [ ] **Observability** — LangSmith tracing with structured run names, tags, metadata, and `@traceable` spans
- [ ] **Built-In Tools** — real, working ReAct tools (DuckDuckGo web search, calculator, and note saving) with live `st.status` feedback
- [ ] **Multi-Format RAG + Hybrid Search** — ingest `.pdf`, `.txt`, `.md`, `.docx`, and web URLs per thread; persist FAISS index + `chunks.json` to disk; retrieve via BM25 + FAISS (Reciprocal Rank Fusion)
- [ ] **Human-in-the-Loop Approval (`interrupt`)** — pause before risky/side-effecting tool calls, review args with Approve/Reject controls, and resume via `Command(resume=...)`
- [ ] **MCP Integration** — dynamic tools from local (`stdio`) and remote (`streamable_http`) MCP servers over an async backend
- [ ] **Tests & Polish** — unit tests for pure helpers, tools, RRF fusion, and HITL routing

---

## Architecture

```mermaid
flowchart LR
    UI["Streamlit UI (frontend.py)"] --> Backend["Backend Facade (backend.py)"]
    Backend --> Loop["Async Event Loop Bridge"]
    Loop --> Graph["LangGraph StateGraph"]
    Graph --> LLM["ChatGoogleGenerativeAI"]
    Graph --> HITL["HITL Approval Gate (interrupt)"]
    HITL --> Tools["ToolNode"]
    Tools --> Search["Web Search (DuckDuckGo)"]
    Tools --> Calc["Calculator / Notes"]
    Tools --> RAG["Hybrid RAG (BM25 + FAISS)"]
    Tools --> MCP["MCP Servers (stdio / HTTP)"]
    Graph --> DB[("SQLite Checkpointer & Metadata")]
    Graph -.-> Obs["LangSmith Observability"]
```

### Graph Execution Loop

```mermaid
flowchart TD
    S(["START"]) --> C["chat_node (Gemini + System Prompt + Tools)"]
    C --> D{"route_after_chat"}
    D -- "No tool_calls" --> E(["END"])
    D -- "Safe tool_calls" --> T["tools (ToolNode)"]
    D -- "Risky tool_calls" --> A["approval_node (interrupt)"]
    A -- "Approved" --> T
    A -- "Rejected (ToolMessage)" --> C
    T --> C
```

---

## Planned Project Structure

```text
Chandra-Gupta/
├── backend.py                  # Public service facade imported by frontend.py
├── frontend.py                 # Thin Streamlit UI entry point
├── README.md                   # Project documentation
├── requirements.txt            # Direct Python dependencies
├── .gitignore                  # Ignores secrets, venv, runtime data
├── mcp_servers/
│   └── math_server.py          # Local stdio MCP server (added with MCP)
├── chandra_gupta/
│   ├── __init__.py
│   ├── config.py               # Typed settings loaded from .env
│   ├── state.py                # LangGraph ChatState definition
│   ├── message_utils.py        # Stream text normalization & UI formatting
│   ├── db.py                   # SQLite checkpointer + thread/doc metadata
│   ├── observability.py        # LangSmith run config, tags, metadata
│   ├── tools.py                # Built-in @tool implementations & RISKY_TOOLS set
│   ├── rag.py                  # Multi-format loaders, FAISS + BM25 hybrid search
│   ├── hitl.py                 # Approval routing & interrupt/resume helpers
│   ├── async_runner.py         # Dedicated asyncio loop bridge for Streamlit
│   ├── mcp_client.py           # MultiServerMCPClient loader with fallback
│   └── graph.py                # StateGraph builder & compiler
└── tests/
    ├── test_message_utils.py
    ├── test_tools.py
    ├── test_rag_hybrid.py
    └── test_hitl.py
```

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| Orchestration | LangGraph 1.x (`StateGraph`, `interrupt`, `Command`) |
| LLM & Embeddings | Google Gemini (`langchain-google-genai`) |
| UI | Streamlit |
| Persistence | SQLite (`langgraph-checkpoint-sqlite`, `aiosqlite`) |
| Hybrid RAG | `pypdf`, `docx2txt`, `beautifulsoup4`, `langchain-text-splitters`, `rank-bm25`, FAISS (`faiss-cpu`) |
| Tools | `langchain-community` (`DuckDuckGoSearchRun`), custom `@tool` functions |
| Protocol | Model Context Protocol (`langchain-mcp-adapters`, `fastmcp`) |
| Observability | LangSmith |

---

## Getting Started

### 1. Clone the repository

```powershell
git clone https://github.com/<your-username>/Chandra-Gupta.git
cd Chandra-Gupta
```

### 2. Create & activate a virtual environment

```powershell
python -m venv botenv
.\botenv\Scripts\Activate.ps1
```

### 3. Install dependencies

Once `requirements.txt` is set up:

```powershell
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root and add your keys:

```env
# Google Gemini (required)
GOOGLE_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-2.5-flash
GEMINI_EMBEDDING_MODEL=text-embedding-004

# LangSmith observability (optional)
LANGSMITH_TRACING=false
LANGSMITH_API_KEY=
LANGSMITH_PROJECT=chandra-gupta

# Remote MCP server URL (optional)
MCP_EXPENSE_URL=
```

> Never commit `.env` or runtime data inside `data/` — both are already excluded by `.gitignore`.

### 5. Run the app

```powershell
streamlit run frontend.py
```

---

## Running Tests

Once tests are added:

```powershell
pytest
```

---

## Observability (LangSmith)

1. Create an API key in [LangSmith](https://smith.langchain.com).
2. Set `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY=...`, and `LANGSMITH_PROJECT=chandra-gupta` in `.env`.
3. Every chat turn, tool call, HITL decision, RAG ingestion, and hybrid retrieval span will appear under your project with `thread_id` metadata.

---

## License

MIT — feel free to learn from, adapt, and extend this project.
