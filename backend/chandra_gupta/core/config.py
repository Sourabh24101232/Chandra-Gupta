"""Centralized application settings loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BACKEND_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = Path(__file__).resolve().parents[3]
PROJECT_ROOT = REPO_ROOT

# Load .env before any LangChain/LangSmith objects are constructed.
load_dotenv(REPO_ROOT / ".env")

# Silence WebBaseLoader warning and identify outbound HTTP requests cleanly.
os.environ.setdefault("USER_AGENT", "Chandra-Gupta/1.0")


@dataclass(frozen=True)
class Settings:
    """Immutable configuration for Chandra-Gupta."""

    google_api_key: str = field(repr=False)
    gemini_model: str
    embedding_model: str
    data_dir: Path
    db_path: Path
    vector_store_dir: Path
    notes_dir: Path
    langsmith_tracing: bool
    langsmith_api_key: str = field(repr=False)
    langsmith_project: str
    summary_trigger_messages: int
    summary_trigger_tokens: int
    keep_recent_messages: int
    rag_upper_threshold: float
    rag_lower_threshold: float
    rag_max_retries: int
    rag_chunk_size: int
    rag_chunk_overlap: int
    tavily_api_key: str = field(repr=False)
    postgres_uri: str = field(repr=False)
    enable_long_term_memory: bool
    mcp_expense_url: str
    api_allowed_origins: tuple[str, ...]
    max_upload_mb: int

    def ensure_directories(self) -> None:
        """Create runtime data directories if they do not already exist."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.vector_store_dir.mkdir(parents=True, exist_ok=True)
        self.notes_dir.mkdir(parents=True, exist_ok=True)


def _as_bool(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def _as_tuple(value: str | None, default: tuple[str, ...]) -> tuple[str, ...]:
    items = tuple(item.strip() for item in (value or "").split(",") if item.strip())
    return items if items else default


def load_settings() -> Settings:
    """Build a Settings instance from the current environment."""
    raw_data_dir = os.getenv("DATA_DIR", "").strip()
    data_dir = Path(raw_data_dir) if raw_data_dir else (REPO_ROOT / "data")
    return Settings(
        google_api_key=os.getenv("GOOGLE_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip(),
        embedding_model=os.getenv(
            "GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"
        ).strip(),
        data_dir=data_dir,
        db_path=data_dir / "chandra_gupta.db",
        vector_store_dir=data_dir / "vector_stores",
        notes_dir=data_dir / "notes",
        langsmith_tracing=_as_bool(os.getenv("LANGSMITH_TRACING")),
        langsmith_api_key=os.getenv("LANGSMITH_API_KEY", "").strip(),
        langsmith_project=os.getenv("LANGSMITH_PROJECT", "chandra-gupta").strip(),
        summary_trigger_messages=int(os.getenv("SUMMARY_TRIGGER_MESSAGES", "12")),
        summary_trigger_tokens=int(os.getenv("SUMMARY_TRIGGER_TOKENS", "3000")),
        keep_recent_messages=int(os.getenv("KEEP_RECENT_MESSAGES", "6")),
        rag_upper_threshold=float(os.getenv("RAG_UPPER_THRESHOLD", "0.7")),
        rag_lower_threshold=float(os.getenv("RAG_LOWER_THRESHOLD", "0.3")),
        rag_max_retries=int(os.getenv("RAG_MAX_RETRIES", "1")),
        rag_chunk_size=int(os.getenv("RAG_CHUNK_SIZE", "1000")),
        rag_chunk_overlap=int(os.getenv("RAG_CHUNK_OVERLAP", "200")),
        tavily_api_key=os.getenv("TAVILY_API_KEY", "").strip(),
        postgres_uri=os.getenv("POSTGRES_URI", "").strip(),
        enable_long_term_memory=_as_bool(os.getenv("ENABLE_LONG_TERM_MEMORY", "true")),
        mcp_expense_url=os.getenv("MCP_EXPENSE_URL", "").strip(),
        api_allowed_origins=_as_tuple(
            os.getenv("API_ALLOWED_ORIGINS"),
            ("http://localhost:8501", "http://localhost:3000"),
        ),
        max_upload_mb=max(1, int(os.getenv("MAX_UPLOAD_MB", "20"))),
    )


settings = load_settings()
