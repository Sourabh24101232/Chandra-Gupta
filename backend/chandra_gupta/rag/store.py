"""Multi-format ingestion, disk persistence, and BM25+FAISS hybrid search (Stage 9)."""

from __future__ import annotations

import ipaddress
import json
import os
import re
import shutil
import socket
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from langchain_community.document_loaders import (
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
    WebBaseLoader,
)
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langsmith import traceable

from chandra_gupta.core.config import settings

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx"}

# In-memory cache keyed by thread_id so repeated queries avoid reloading FAISS.
_STORE_CACHE: dict[str, tuple[FAISS, list[Document]]] = {}


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    """Create the configured Google Gemini embeddings client."""
    if not settings.google_api_key:
        raise ValueError(
            "GOOGLE_API_KEY is missing. Add it to Chandra-Gupta/.env before indexing documents."
        )
    return GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,
        google_api_key=settings.google_api_key,
    )


def _thread_store_dir(thread_id: str) -> Path:
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", str(thread_id))
    return settings.vector_store_dir / safe_id


def _chunks_path(thread_id: str) -> Path:
    return _thread_store_dir(thread_id) / "chunks.json"


def _faiss_dir(thread_id: str) -> Path:
    return _thread_store_dir(thread_id) / "faiss_index"


def clear_thread_cache(thread_id: str | None = None) -> None:
    """Drop cached retrievers for one thread (or all threads)."""
    if thread_id is None:
        _STORE_CACHE.clear()
    else:
        _STORE_CACHE.pop(str(thread_id), None)


def delete_thread_vector_store(thread_id: str) -> None:
    """Remove persisted FAISS index and chunks.json for a deleted thread."""
    clear_thread_cache(thread_id)
    target = _thread_store_dir(thread_id)
    if target.exists():
        shutil.rmtree(target, ignore_errors=True)


def validate_public_url(url: str) -> str:
    """Validate that `url` uses http/https and does not target local/private IPs."""
    cleaned = (url or "").strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("URL must start with http:// or https:// and include a host.")

    hostname = parsed.hostname.lower()
    if hostname in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("Localhost URLs are not allowed.")

    def _is_blocked_ip(raw_ip: str) -> bool:
        ip = ipaddress.ip_address(raw_ip)
        return (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        )

    # Check literal IP directly (works offline too).
    try:
        if _is_blocked_ip(hostname):
            raise ValueError(f"Blocked private/local IP address: {hostname}")
        return cleaned
    except ValueError as exc:
        if "Blocked private/local" in str(exc):
            raise

    # Resolve hostname DNS entries and reject any private/loopback target.
    try:
        addr_info = socket.getaddrinfo(hostname, None)
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve hostname '{hostname}'.") from exc

    for entry in addr_info:
        ip_str = entry[4][0]
        if _is_blocked_ip(ip_str):
            raise ValueError(f"Host '{hostname}' resolves to a blocked address.")

    return cleaned


def load_documents_from_file(file_path: Path, source_name: str) -> tuple[list[Document], str]:
    """Dispatch the right LangChain document loader based on file extension."""
    ext = Path(source_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    if ext == ".pdf":
        docs = PyPDFLoader(str(file_path)).load()
        source_type = "pdf"
    elif ext in {".txt", ".md"}:
        docs = TextLoader(str(file_path), encoding="utf-8").load()
        source_type = ext.lstrip(".")
    else:
        docs = Docx2txtLoader(str(file_path)).load()
        source_type = "docx"

    for doc in docs:
        doc.metadata = {
            **doc.metadata,
            "source": source_name,
            "source_type": source_type,
        }
    return docs, source_type


def load_documents_from_url(url: str) -> tuple[list[Document], str]:
    """Validate and fetch a public web page into LangChain Documents."""
    safe_url = validate_public_url(url)
    docs = WebBaseLoader(safe_url).load()
    for doc in docs:
        doc.metadata = {
            **doc.metadata,
            "source": safe_url,
            "source_type": "url",
        }
    return docs, "url"


def _save_chunks_json(path: Path, chunks: list[Document]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {"page_content": doc.page_content, "metadata": doc.metadata}
        for doc in chunks
    ]
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_chunks_json(path: Path) -> list[Document]:
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        Document(page_content=item["page_content"], metadata=item.get("metadata", {}))
        for item in raw
    ]


def _load_thread_store(thread_id: str) -> tuple[FAISS, list[Document]] | None:
    tid = str(thread_id)
    if tid in _STORE_CACHE:
        return _STORE_CACHE[tid]

    faiss_path = _faiss_dir(tid)
    chunks_file = _chunks_path(tid)
    if not faiss_path.exists() or not chunks_file.exists():
        return None

    vector_store = FAISS.load_local(
        str(faiss_path),
        get_embeddings(),
        allow_dangerous_deserialization=True,
    )
    chunks = _load_chunks_json(chunks_file)
    _STORE_CACHE[tid] = (vector_store, chunks)
    return _STORE_CACHE[tid]


def ingest_documents(
    docs: list[Document],
    *,
    thread_id: str,
    source_name: str,
    source_type: str,
) -> dict[str, Any]:
    """Chunk, embed, merge into FAISS, and persist chunks.json for `thread_id`."""
    if not docs:
        raise ValueError(f"No readable text extracted from '{source_name}'.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.rag_chunk_size,
        chunk_overlap=settings.rag_chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    if not chunks:
        raise ValueError(f"No text chunks produced from '{source_name}'.")

    for doc in chunks:
        doc.metadata = {
            **doc.metadata,
            "source": source_name,
            "source_type": source_type,
        }

    tid = str(thread_id)
    store_dir = _thread_store_dir(tid)
    store_dir.mkdir(parents=True, exist_ok=True)
    embeddings = get_embeddings()

    existing = _load_thread_store(tid)
    if existing is not None:
        vector_store, existing_chunks = existing
        vector_store.add_documents(chunks)
        all_chunks = existing_chunks + chunks
    else:
        vector_store = FAISS.from_documents(chunks, embeddings)
        all_chunks = chunks

    vector_store.save_local(str(_faiss_dir(tid)))
    _save_chunks_json(_chunks_path(tid), all_chunks)
    _STORE_CACHE[tid] = (vector_store, all_chunks)

    return {
        "source_name": source_name,
        "source_type": source_type,
        "item_count": len(docs),
        "chunk_count": len(chunks),
        "store_dir": str(store_dir),
    }


@traceable(name="ingest_file")
def ingest_file(file_bytes: bytes, *, thread_id: str, filename: str) -> dict[str, Any]:
    """Ingest uploaded bytes (.pdf/.txt/.md/.docx) into `thread_id`'s store."""
    if not file_bytes:
        raise ValueError("Uploaded file is empty.")

    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp.write(file_bytes)
        tmp_path = Path(tmp.name)

    try:
        docs, source_type = load_documents_from_file(tmp_path, source_name=filename)
        return ingest_documents(
            docs,
            thread_id=thread_id,
            source_name=filename,
            source_type=source_type,
        )
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


@traceable(name="ingest_url")
def ingest_url(url: str, *, thread_id: str) -> dict[str, Any]:
    """Fetch a validated public web URL and index it into `thread_id`'s store."""
    docs, source_type = load_documents_from_url(url)
    return ingest_documents(
        docs,
        thread_id=thread_id,
        source_name=url.strip(),
        source_type=source_type,
    )


def reciprocal_rank_fusion(
    dense_docs: list[Document],
    sparse_docs: list[Document],
    *,
    k: int = 60,
    top_k: int = 6,
) -> list[Document]:
    """Fuse dense (FAISS) and sparse (BM25) rankings via Reciprocal Rank Fusion."""
    scores: dict[str, float] = {}
    doc_map: dict[str, Document] = {}

    def _fingerprint(doc: Document) -> str:
        return f"{doc.metadata.get('source', '')}|{doc.metadata.get('page', '')}|{doc.page_content.strip()}"

    for ranked_list in (dense_docs, sparse_docs):
        seen_in_list: set[str] = set()
        for rank, doc in enumerate(ranked_list, start=1):
            fp = _fingerprint(doc)
            if fp in seen_in_list:
                continue
            seen_in_list.add(fp)
            scores[fp] = scores.get(fp, 0.0) + 1.0 / (k + rank)
            doc_map[fp] = doc

    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
    return [doc_map[fp] for fp, _score in ordered]


def hybrid_retrieve(query: str, *, thread_id: str, k: int = 6) -> list[Document]:
    """Retrieve relevant chunks for `thread_id` using FAISS + BM25 fused with RRF."""
    loaded = _load_thread_store(thread_id)
    if loaded is None:
        return []

    vector_store, all_chunks = loaded
    if not all_chunks:
        return []

    dense_docs = vector_store.similarity_search(query, k=k)
    bm25 = BM25Retriever.from_documents(all_chunks)
    bm25.k = k
    sparse_docs = bm25.invoke(query)

    return reciprocal_rank_fusion(dense_docs, sparse_docs, k=60, top_k=k)
