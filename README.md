# Chandra-Gupta

**Self-Reflective RAG & Agentic Workflow Engine** — a modular, API-first AI service focused on **evaluated RAG quality**, **durable cross-thread memory**, **human-in-the-loop safety**, **YouTube knowledge synthesis**, and **MCP tool interoperability**.

Built with **Python**, **LangGraph 1.x**, **Google Gemini (`langchain-google-genai`)**, **FastAPI + SSE**, **Next.js + TypeScript + Tailwind CSS**, **PostgreSQL in Docker**, **FAISS + BM25**, **Tavily**, **MCP**, and **LangSmith**.

> **Status:** Core AI engine, FastAPI + SSE service, RAG evaluation suite, and bespoke Next.js workspace are implemented.

---

## Core Capabilities

- **Self-Reflective & Corrective RAG (Hybrid + CRAG + Self-RAG)**
  - Multi-format ingestion (`.pdf`, `.txt`, `.md`, `.docx`, web URLs) with disk-persisted FAISS + BM25 (`chunks.json`) hybrid search fused via Reciprocal Rank Fusion (RRF).
  - **CRAG:** relevance scoring against upper/lower thresholds (`Correct` / `Ambiguous` / `Incorrect`), sentence-strip knowledge refinement, query rewriting, and **Tavily** web search fallback.
  - **Self-RAG:** retrieval-need gate, grounding verification (`IsSup`), and answer usefulness check (`IsUse`) with bounded retries.
- **YouTube Transcript → Detailed Notes**
  - Extracts transcripts from YouTube URLs (`watch?v=`, `youtu.be/`, `shorts/`, `embed/`) and generates structured, timestamped Markdown notes using chunked Map-Reduce synthesis (TL;DR, key concepts, section-by-section notes, examples, and review questions), optionally indexed for follow-up RAG Q&A.
- **Unified Durable Memory (PostgreSQL + Docker)**
  - Single pooled `pgvector/pgvector:pg16` database backing both short-term thread checkpoints (`PostgresSaver`) and long-term cross-thread user memories (`PostgresStore`) — with SQLite available for zero-Docker local dev.
  - Separates read-only personalization retrieval, Pydantic structured extraction (`MemoryDecision`), and two-layer `is_new` + normalized text deduplication.
- **Human-in-the-Loop (HITL) Safety**
  - Pauses execution via LangGraph `interrupt()` before risky/side-effecting tool calls so users can inspect arguments and **Approve** or **Reject** with durable resume (`Command(resume=...)`).
- **Dynamic Tooling & MCP Interoperability**
  - Integrates external tools from local (`stdio`) and remote (`streamable_http`) **Model Context Protocol (MCP)** servers over a non-blocking async backend with graceful fallbacks.
- **API-First Service & Research Workspace**
  - Typed **FastAPI + Server-Sent Events (SSE)** backend with lifespan-managed pools and OpenAPI docs, paired with a standalone **Next.js + TypeScript + Tailwind CSS** workspace (verification drawer, HITL approval review, memory manager, YouTube notes, and MCP status).
- **Observability & Evaluation**
  - Structured **LangSmith** tracing (`run_name`, tags, `thread_id`, `user_id`, `@traceable` spans) plus a reproducible `eval/` benchmark comparing Basic FAISS vs Hybrid RRF vs CRAG + Self-RAG.

---

## Architecture

```mermaid
flowchart LR
    Client["Next.js + TS Workspace (frontend/)"] --> API["FastAPI + SSE (backend/api.py)"]
    API --> Engine["Engine Facade (backend/engine.py)"]
    Engine --> Loop["Async Event Loop Bridge"]
    Loop --> Graph["LangGraph StateGraph"]
    Graph --> LLM["ChatGoogleGenerativeAI"]
    Graph --> HITL["HITL Approval Gate (interrupt)"]
    HITL --> Tools["ToolNode"]
    Tools --> Search["Tavily Search (fallback: DDG)"]
    Tools --> Calc["Calculator / Notes"]
    Tools --> YT["YouTube Transcript -> Notes"]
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

## API Surface (FastAPI + SSE)

| Method & Endpoint | Purpose |
| :--- | :--- |
| `GET /health` | Reports PostgreSQL, MCP server, and LangSmith tracing status |
| `POST /chat/stream` | Streams SSE events (`token`, `tool_start`, `tool_end`, `rag_meta`, `approval_required`, `done`) |
| `GET /threads` · `GET /threads/{thread_id}/messages` · `DELETE /threads/{thread_id}` | List, resume, and delete conversation threads |
| `POST /ingest/file` · `POST /ingest/url` · `GET /threads/{thread_id}/documents` | Ingest `.pdf`/`.txt`/`.md`/`.docx`/URLs and inspect indexed sources |
| `POST /youtube/notes` | Fetch YouTube transcript, generate timestamped Markdown notes, optionally index for RAG Q&A |
| `GET /approvals/{thread_id}` · `POST /approvals/{thread_id}/resume` | Inspect paused risky tool calls and resume with Approve/Reject |
| `GET /memories/{user_id}` · `DELETE /memories/{user_id}/{memory_id}` | Inspect and delete long-term user memories |
| `GET /tools` | Lists active built-in, RAG, and MCP tools with HITL policy flags |

Interactive OpenAPI docs are served at `http://localhost:8000/docs`.

---

## RAG Evaluation Benchmarks

Evaluated on `eval/dataset.json` across semantic, exact-keyword, out-of-doc, ambiguous, and non-RAG queries:

| Pipeline | Faithfulness | Answer Relevance | Retrieval Skip Acc. | Avg Latency | Avg LLM Calls |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Basic FAISS RAG | — | — | N/A | — | — |
| Hybrid RAG (BM25 + FAISS RRF) | — | — | N/A | — | — |
| **Advanced (CRAG + Self-RAG)** | — | — | — | — | — |

*(Metrics will be updated with measured output from `python eval/run_eval.py`.)*

---

## Project Structure

```text
Chandra-Gupta/
├── backend/                          # Self-contained Python AI service
│   ├── api.py                        # FastAPI + SSE HTTP service
│   ├── engine.py                     # Public engine facade
│   ├── requirements.txt              # Python dependencies
│   ├── mcp_servers/                  # Local stdio MCP servers
│   │   └── math_server.py
│   └── chandra_gupta/                # Domain-grouped core package
│       ├── core/                     # config, state, observability, message_utils, async_runner
│       ├── agent/                    # graph, hitl, summarizer, tools, mcp_client
│       ├── rag/                      # store (FAISS+BM25/RRF), pipeline (CRAG+Self-RAG), youtube
│       └── persistence/              # sqlite (dev fallback), postgres (Saver + LTM Store)
├── frontend/                         # Standalone Next.js + TypeScript workspace
│   └── src/
│       ├── app/                      # App Router layout, globals.css & workspace shell
│       ├── components/               # Workspace components + ui/ base primitives
│       └── lib/                      # Typed REST & SSE client
├── eval/                             # Reproducible RAG evaluation corpus & benchmark runner
├── tests/                            # Offline pytest suite (core, RAG, HITL, memory, API)
├── docker-compose.yml                # Full-stack Compose (postgres + api + frontend)
└── README.md
```

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| Frontend Workspace | Next.js (App Router), TypeScript, Tailwind CSS (custom design system), `lucide-react`, `react-markdown`, `remark-gfm` |
| API & Streaming | FastAPI, Uvicorn, Server-Sent Events (SSE) |
| Orchestration | LangGraph 1.x (`StateGraph`, subgraphs, `interrupt`, `Command`, `PostgresSaver`, `PostgresStore`) |
| LLM & Embeddings | Google Gemini (`langchain-google-genai`) |
| Persistence | PostgreSQL 16 in Docker (`pgvector/pgvector:pg16`, `psycopg[binary,pool]`, `langgraph-checkpoint-postgres`) + SQLite local dev mode |
| Advanced RAG | `pypdf`, `docx2txt`, `beautifulsoup4`, `langchain-text-splitters`, `rank-bm25`, FAISS (`faiss-cpu`), `langchain-tavily` |
| YouTube Notes | `youtube-transcript-api` + chunked map-reduce synthesis |
| Protocol | Model Context Protocol (`langchain-mcp-adapters`, `fastmcp`) |
| Observability & Evals | LangSmith + custom `eval/` benchmark suite |

---

## Getting Started

### 1. Clone & activate virtual environment

```powershell
git clone https://github.com/Sourabh24101232/Chandra-Gupta.git
cd Chandra-Gupta
python -m venv botenv
.\botenv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
```

### 2. Configure `.env`

```env
# Google Gemini (required)
GOOGLE_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_EMBEDDING_MODEL=gemini-embedding-001

# Tavily web search (optional — enables CRAG web fallback)
TAVILY_API_KEY=

# LangSmith observability (optional)
LANGSMITH_TRACING=false
LANGSMITH_API_KEY=
LANGSMITH_PROJECT=chandra-gupta

# Unified PostgreSQL backend in Docker (optional — SQLite used for local dev)
POSTGRES_DB=chandra_gupta
POSTGRES_USER=chandra
POSTGRES_PASSWORD=your_local_password_here
POSTGRES_URI=postgresql://chandra:your_local_password_here@localhost:5432/chandra_gupta
ENABLE_LONG_TERM_MEMORY=true

# Remote MCP server URL & CORS (optional)
MCP_EXPENSE_URL=
API_ALLOWED_ORIGINS=http://localhost:3000
```

> Never commit `.env`, `frontend/.env.local`, or runtime files inside `data/`.

### 3. Run

**Option A — Full stack with Docker Compose (single command):**

```powershell
docker compose up --build -d
docker compose ps
```

- Frontend workspace: `http://localhost:3000`
- FastAPI & OpenAPI docs: `http://localhost:8000/docs`

**Option B — Local development:**

```powershell
# Start PostgreSQL (optional — SQLite used as fallback when stopped)
docker compose up -d postgres

# Start the FastAPI + SSE service -> http://localhost:8000/docs
uvicorn api:app --reload --app-dir backend

# Start the Next.js workspace -> http://localhost:3000
cd frontend
npm install
npm run dev
```

### 4. Tests & Evaluations

```powershell
pip install pytest ruff
pytest -v
ruff check backend eval tests
python eval/run_eval.py
```

---

## License

MIT — feel free to learn from, adapt, and extend this project.
