# Chandra-Gupta

**Self-Reflective RAG & Agentic Workflow Engine** — a modular, API-first AI service focused on **evaluated RAG quality**, **durable cross-thread memory**, **human-in-the-loop safety**, and **MCP tool interoperability**.

Built from scratch with **Python**, **LangGraph 1.x**, **Google Gemini (`langchain-google-genai`)**, **FastAPI + SSE**, **Next.js + TypeScript + shadcn/ui**, **PostgreSQL in Docker**, **FAISS + BM25**, **Tavily**, **MCP**, and **LangSmith**.

> **Status:** Stage 4 complete — core LangGraph engine, streaming Streamlit dev/demo client, and multi-thread resume chat are ready. Remaining stages are being built incrementally.

---

## Why This Project Exists

Most LLM demos stop at naive retrieve-then-generate scripts trapped inside a prototype UI. **Chandra-Gupta** focuses on the engineering problems that matter in production AI systems:

- **Measured RAG Reliability** — combines multi-format hybrid search (BM25 + FAISS via RRF) with **CRAG** (threshold grading, sentence-strip refinement, query rewriting + Tavily fallback) and **Self-RAG** (retrieval-need gate, grounding check, usefulness check), benchmarked head-to-head against basic RAG.
- **Unified Durable Memory** — runs a single Dockerized PostgreSQL (`pgvector/pgvector:pg16`) backend with connection pooling for both **short-term thread checkpoints** (`PostgresSaver`) and **long-term cross-thread user memory** (`PostgresStore`) with `is_new` deduplication.
- **Auditable Safety & Extensibility** — enforces durable `interrupt()`-based human-in-the-loop approvals for risky tool calls and loads external tools dynamically via **MCP** (`stdio` / `streamable_http`).
- **API-First Service Architecture** — exposes a typed **FastAPI + Server-Sent Events (SSE)** backend with lifespan-managed async pools, OpenAPI docs, and full LangSmith tracing.

---

## Roadmap

- [x] **Core LangGraph Engine** — stateful graph powered by Google Gemini (`ChatGoogleGenerativeAI`) with `InMemorySaver` persistence
- [x] **Dev/Demo Client (Streamlit)** — lightweight interactive UI for rapid stage-by-stage testing
- [x] **Token Streaming** — real-time streaming via LangGraph `stream_mode="messages"`
- [x] **Multi-Thread & Resume** — create, switch, and resume conversations by `thread_id`
- [ ] **Local Dev Checkpoints (SQLite)** — zero-setup persistence during early local iteration
- [ ] **Observability (LangSmith)** — structured run names, tags, metadata (`thread_id`, `user_id`), and `@traceable` spans
- [ ] **Tools & ReAct Loop** — Tavily web search (optional keyless DuckDuckGo fallback) & calculator with live status events
- [ ] **Advanced RAG (Hybrid + CRAG + Self-RAG)** — multi-format ingestion (`.pdf`, `.txt`, `.md`, `.docx`, web URLs), persisted FAISS + BM25 (`chunks.json`), RRF fusion, threshold grading, sentence-strip refinement, Tavily query-rewrite fallback, retrieval-need gate, `IsSup` grounding check, and `IsUse` usefulness check
- [ ] **Human-in-the-Loop Approval (`interrupt`)** — pause risky/side-effecting tool calls, inspect JSON args, Approve/Reject, and resume durably via `Command(resume=...)`
- [ ] **Unified PostgreSQL + Docker** — single pooled `pgvector/pgvector:pg16` backend for `PostgresSaver` checkpoints and `PostgresStore` long-term memory:
  - *Memory Retrieval (Read-Only Personalisation Flow)*
  - *Memory Creation & Structured Extraction (Write Flow — `MemoryDecision`)*
  - *Deduplication Strategy (`is_new` flag + normalized text guard)*
- [ ] **MCP Integration & Async Engine** — local (`stdio`) and remote (`streamable_http`) MCP servers on a non-blocking async backend
- [ ] **FastAPI + SSE Serving Layer** — typed REST + streaming API (`/chat/stream`, `/ingest`, `/approvals`, `/memories`, `/tools`, `/health`)
- [ ] **RAG Evaluation Benchmark (`eval/`)** — reproducible comparison of Basic FAISS vs Hybrid RRF vs CRAG + Self-RAG
- [ ] **AI Console Frontend (`web/`: Next.js + TypeScript + shadcn/ui)** — thin App Router client over FastAPI SSE with RAG Inspector (`Badge`, `Sheet`/`Collapsible`), HITL Approval Banner (`Alert`/`Card`), Memory Manager, Knowledge Base uploader, and MCP health panel
- [ ] **Tests, Demo Media & `v1.0.0` Release** — unit + API smoke tests, demo GIF, and final docs

---

## Architecture

```mermaid
flowchart LR
    Client["Next.js + TS + shadcn/ui Console (web/)"] --> API["FastAPI + SSE Service (api.py)"]
    API --> Engine["Engine Facade (backend.py)"]
    Engine --> Loop["Async Event Loop Bridge"]
    Loop --> Graph["LangGraph StateGraph"]
    Graph --> LLM["ChatGoogleGenerativeAI"]
    Graph --> HITL["HITL Approval Gate (interrupt)"]
    HITL --> Tools["ToolNode"]
    Tools --> Search["Tavily Search (fallback: DDG)"]
    Tools --> Calc["Calculator / Notes"]
    Tools --> RAG["Advanced RAG Subgraph (Hybrid + CRAG + Self-RAG)"]
    Tools --> MCP["MCP Servers (stdio / HTTP)"]
    Graph --> PG[("PostgreSQL in Docker (Checkpoints + LTM + Pool)")]
    Graph -.-> Obs["LangSmith Observability & Evals"]
```

### Main Graph Execution Loop

```mermaid
flowchart TD
    S(["START"]) --> C["chat_node (Retrieve LTM -> Gemini + Tools)"]
    C --> D{"route_after_chat"}
    D -- "No tool_calls" --> R["remember_node (Extract + is_new Dedup -> Postgres)"]
    R --> E(["END"])
    D -- "Safe tool_calls" --> T["tools (ToolNode)"]
    D -- "Risky tool_calls" --> A["approval_node (interrupt)"]
    A -- "Approved" --> T
    A -- "Rejected (ToolMessage)" --> C
    T --> C
```

### Advanced RAG Subgraph (CRAG + Self-RAG)

```mermaid
flowchart TD
    Q(["Query"]) --> NR{"Self-RAG: decide_retrieval"}
    NR -- "No retrieval needed" --> GEN_NO["generate_direct"]
    GEN_NO --> DONE(["Return Answer"])
    NR -- "Needs retrieval" --> RET["hybrid_retrieve (BM25 + FAISS + RRF)"]
    RET --> EVAL["CRAG: eval_documents (0.0-1.0)"]
    EVAL --> VERDICT{"Verdict vs Thresholds"}
    VERDICT -- "Correct (>= 0.7)" --> REF["CRAG: refine_knowledge (sentence strips)"]
    VERDICT -- "Ambiguous (0.3-0.7)" --> RW["rewrite_query"]
    VERDICT -- "Incorrect (< 0.3)" --> RW
    RW --> WEB["web_search (Tavily)"]
    WEB --> REF
    REF --> GEN["generate_answer (Grounded)"]
    GEN --> SUP{"Self-RAG: check_grounding (IsSup)"}
    SUP -- "Unsupported & retries left" --> GEN
    SUP -- "Supported" --> USE{"Self-RAG: check_usefulness (IsUse)"}
    USE -- "Not useful & retries left" --> RW
    USE -- "Useful / max retries" --> DONE
```

---

## Planned API Surface (Stage 12 — FastAPI + SSE)

| Method & Endpoint | Purpose |
| :--- | :--- |
| `GET /health` | Reports PostgreSQL, MCP server, and LangSmith tracing status |
| `POST /chat/stream` | Streams SSE events (`token`, `tool_start`, `tool_end`, `rag_meta`, `approval_required`, `done`) |
| `GET /threads` · `GET /threads/{thread_id}/messages` · `DELETE /threads/{thread_id}` | List, resume, and delete conversation threads |
| `POST /ingest/file` · `POST /ingest/url` · `GET /threads/{thread_id}/documents` | Ingest `.pdf`/`.txt`/`.md`/`.docx`/URLs and inspect indexed sources |
| `GET /approvals/{thread_id}` · `POST /approvals/{thread_id}/resume` | Inspect paused risky tool calls and resume with Approve/Reject |
| `GET /memories/{user_id}` · `DELETE /memories/{user_id}/{memory_id}` | Inspect and delete long-term user memories |
| `GET /tools` | Lists active built-in, RAG, and MCP tools with HITL policy flags |

Interactive OpenAPI docs will be served at `http://localhost:8000/docs`.

---

## Evaluation Benchmark (Pending Stage 13)

Measured on a curated 20–30 query dataset (`eval/dataset.json`) spanning semantic, exact-keyword, out-of-doc, ambiguous, and non-RAG queries:

| Pipeline | Faithfulness | Answer Relevance | Retrieval Skip Acc. | Avg Latency | Avg LLM Calls |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Basic FAISS RAG | TBD | TBD | N/A | TBD | TBD |
| Hybrid RAG (BM25 + FAISS RRF) | TBD | TBD | N/A | TBD | TBD |
| **Advanced (CRAG + Self-RAG)** | TBD | TBD | TBD | TBD | TBD |

*(Numbers will be populated strictly from measured `python eval/run_eval.py` runs.)*

---

## Planned Project Structure

```text
Chandra-Gupta/
├── api.py                      # FastAPI + SSE HTTP service (primary backend API)
├── backend.py                  # Engine facade imported by api.py & frontend.py
├── frontend.py                 # Optional Streamlit dev/demo client
├── web/                        # Thin Next.js + TypeScript + shadcn/ui AI Console
│   ├── src/app/                # App Router pages & layout
│   ├── src/components/         # chat-stream, rag-inspector, approval-banner, sidebar-panel
│   ├── src/components/ui/      # shadcn/ui primitives (Badge, Card, Alert, Sheet, Tabs...)
│   ├── src/lib/api.ts          # Typed REST + SSE stream client talking to FastAPI
│   └── package.json
├── docker-compose.yml          # PostgreSQL container (checkpoints + LTM)
├── README.md                   # Project documentation
├── requirements.txt            # Direct Python dependencies
├── .gitignore                  # Ignores secrets, venv, runtime data
├── eval/
│   ├── dataset.json            # Curated RAG evaluation queries
│   ├── run_eval.py             # Benchmark runner (Basic vs Hybrid vs CRAG+Self-RAG)
│   └── results.md              # Generated evaluation metrics table
├── mcp_servers/
│   └── math_server.py          # Local stdio MCP server
├── chandra_gupta/
│   ├── __init__.py
│   ├── config.py               # Typed settings loaded from .env
│   ├── state.py                # LangGraph ChatState definition
│   ├── message_utils.py        # Stream text normalization & UI formatting
│   ├── db.py                   # Local SQLite dev checkpointer & metadata
│   ├── observability.py        # LangSmith run config, tags, metadata
│   ├── tools.py                # Built-in @tool definitions & RISKY_TOOLS policy
│   ├── rag.py                  # Multi-format loaders, FAISS + BM25 hybrid search
│   ├── rag_graph.py            # CRAG + Self-RAG LangGraph subgraph
│   ├── hitl.py                 # Approval routing & interrupt/resume helpers
│   ├── memory.py               # Unified PostgresSaver + PostgresStore LTM (is_new dedup)
│   ├── async_runner.py         # Dedicated asyncio event-loop bridge
│   ├── mcp_client.py           # MultiServerMCPClient loader with fallback
│   └── graph.py                # Main StateGraph builder & compiler
└── tests/
    ├── test_message_utils.py
    ├── test_tools.py
    ├── test_rag_hybrid.py
    ├── test_hitl.py
    ├── test_memory.py
    └── test_api.py
```

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| Frontend Console | Next.js (App Router), TypeScript, Tailwind CSS, shadcn/ui, `lucide-react`, `react-markdown` |
| API & Streaming | FastAPI, Uvicorn, Server-Sent Events (SSE) |
| Orchestration | LangGraph 1.x (`StateGraph`, subgraphs, `interrupt`, `Command`, `PostgresSaver`, `PostgresStore`) |
| LLM & Embeddings | Google Gemini (`langchain-google-genai`) |
| Persistence | PostgreSQL 16 in Docker (`pgvector/pgvector:pg16`, `psycopg[binary,pool]`, `langgraph-checkpoint-postgres`) + optional local SQLite dev mode |
| Advanced RAG | `pypdf`, `docx2txt`, `beautifulsoup4`, `langchain-text-splitters`, `rank-bm25`, FAISS (`faiss-cpu`), `langchain-tavily` (CRAG + Self-RAG) |
| Protocol | Model Context Protocol (`langchain-mcp-adapters`, `fastmcp`) |
| Observability & Evals | LangSmith + custom `eval/` benchmark suite |
| Dev/Demo UI | Streamlit *(optional thin client)* |

---

## Getting Started

### 1. Clone the repository

```powershell
git clone https://github.com/Sourabh24101232/Chandra-Gupta.git
cd Chandra-Gupta
```

### 2. Create & activate a virtual environment

```powershell
python -m venv botenv
.\botenv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
# Google Gemini (required)
GOOGLE_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-2.5-flash
GEMINI_EMBEDDING_MODEL=text-embedding-004

# Tavily web search for tools & CRAG fallback (Stage 7/8)
TAVILY_API_KEY=your_tavily_api_key_here

# LangSmith observability (optional)
LANGSMITH_TRACING=false
LANGSMITH_API_KEY=
LANGSMITH_PROJECT=chandra-gupta

# Unified PostgreSQL backend in Docker (Stage 10)
POSTGRES_DB=chandra_gupta
POSTGRES_USER=chandra
POSTGRES_PASSWORD=your_local_password_here
POSTGRES_URI=postgresql://chandra:your_local_password_here@localhost:5432/chandra_gupta
ENABLE_LONG_TERM_MEMORY=true

# Remote MCP server URL (optional)
MCP_EXPENSE_URL=

# FastAPI CORS origins (Stage 12)
API_ALLOWED_ORIGINS=http://localhost:8501,http://localhost:3000
```

> Never commit `.env` or runtime data inside `data/` — both are excluded by `.gitignore`.

### 5. Start PostgreSQL with Docker (Stage 10+)

```powershell
docker compose up -d
docker compose ps
```

### 6. Run the Backend, Frontend & Demo Client

```powershell
# Primary API service (Stage 12+) -> http://localhost:8000/docs
uvicorn api:app --reload

# Next.js + TypeScript + shadcn/ui AI Console (Stage 14+) -> http://localhost:3000
cd web
npm install
npm run dev

# Optional Streamlit dev/demo client (Stages 2-11)
streamlit run frontend.py
```

For `web/`, create `web/.env.local`:

```env
NEXT_PUBLIC_API_URL=http://localhost:8000
```

---

## Running Tests & Evaluations

```powershell
pytest                  # Unit & API smoke tests (Stage 15+)
python eval/run_eval.py # RAG benchmark suite (Stage 13+)
```

---

## License

MIT — feel free to learn from, adapt, and extend this project.
