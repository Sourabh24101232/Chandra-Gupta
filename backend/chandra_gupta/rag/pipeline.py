"""Advanced RAG subgraph combining CRAG + Self-RAG (Stage 9)."""

from __future__ import annotations

import re
from typing import Any, Literal, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, tool
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from chandra_gupta.core.config import settings
from chandra_gupta.core.message_utils import extract_text
from chandra_gupta.rag.store import hybrid_retrieve
from chandra_gupta.agent.tools import build_web_search_tool


# ----------------------------- Pydantic Graders ------------------------------
class RetrievalNeed(BaseModel):
    need_retrieval: bool = Field(
        description="True if answering accurately requires looking up indexed documents or web facts."
    )
    reason: str


class DocScore(BaseModel):
    score: float = Field(
        ge=0.0,
        le=1.0,
        description="Relevance score from 0.0 (irrelevant) to 1.0 (directly answers the query).",
    )
    reason: str


class StripFilter(BaseModel):
    relevant_indices: list[int] = Field(
        default_factory=list,
        description="0-based indices of sentence strips that directly help answer the query.",
    )


class RewrittenQuery(BaseModel):
    query: str = Field(
        description="Concise search-engine-friendly query rewrite preserving exact intent."
    )


class GroundingVerdict(BaseModel):
    level: Literal["fully_supported", "partially_supported", "not_supported"]
    reason: str


class UsefulnessVerdict(BaseModel):
    useful: bool
    reason: str


# ----------------------------- Pure Helpers ----------------------------------
def split_into_strips(text: str, min_len: int = 20) -> list[str]:
    """Split text into clean sentence-like strips for CRAG knowledge refinement."""
    if not text:
        return []
    raw_parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [part.strip() for part in raw_parts if len(part.strip()) >= min_len]


def classify_verdict(
    scores: list[float],
    upper: float | None = None,
    lower: float | None = None,
) -> Literal["correct", "ambiguous", "incorrect"]:
    """Classify CRAG retrieval quality against upper and lower thresholds."""
    hi = settings.rag_upper_threshold if upper is None else upper
    lo = settings.rag_lower_threshold if lower is None else lower
    if not scores:
        return "incorrect"
    max_score = max(scores)
    if max_score >= hi:
        return "correct"
    if max_score < lo:
        return "incorrect"
    return "ambiguous"


def _extract_web_documents(raw_result: Any, query: str) -> list[Document]:
    """Normalize Tavily dict/list output or DuckDuckGo text output into Documents."""
    docs: list[Document] = []
    if isinstance(raw_result, dict) and isinstance(raw_result.get("results"), list):
        for item in raw_result["results"]:
            content = str(item.get("content") or item.get("snippet") or "").strip()
            if content:
                docs.append(
                    Document(
                        page_content=content,
                        metadata={
                            "source": item.get("url") or "web_search",
                            "source_type": "web",
                        },
                    )
                )
    elif isinstance(raw_result, list):
        for item in raw_result:
            if isinstance(item, dict):
                content = str(item.get("content") or item.get("snippet") or "").strip()
                if content:
                    docs.append(
                        Document(
                            page_content=content,
                            metadata={
                                "source": item.get("url") or "web_search",
                                "source_type": "web",
                            },
                        )
                    )
    elif isinstance(raw_result, str) and raw_result.strip():
        docs.append(
            Document(
                page_content=raw_result.strip(),
                metadata={"source": f"web_search:{query}", "source_type": "web"},
            )
        )
    return docs


def _summarize_sources(docs: list[Document]) -> list[dict[str, Any]]:
    seen: set[tuple[str, Any]] = set()
    sources: list[dict[str, Any]] = []
    for doc in docs:
        name = str(doc.metadata.get("source", "unknown"))
        page = doc.metadata.get("page")
        key = (name, page)
        if key in seen:
            continue
        seen.add(key)
        entry: dict[str, Any] = {
            "source": name,
            "source_type": str(doc.metadata.get("source_type", "doc")),
        }
        if page is not None:
            entry["page"] = page
        sources.append(entry)
    return sources


# ----------------------------- Subgraph State --------------------------------
class RagState(TypedDict, total=False):
    query: str
    rewritten_query: str
    thread_id: str
    need_retrieval: bool
    docs: list[Document]
    doc_scores: list[float]
    verdict: Literal["correct", "ambiguous", "incorrect", "skipped"]
    used_web_fallback: bool
    web_docs: list[Document]
    refined_strips: list[str]
    answer: str
    grounding: str
    useful: bool
    retries: int
    sources: list[dict[str, Any]]
    trace_notes: list[str]


def build_rag_subgraph(llm):
    """Build and compile the CRAG + Self-RAG LangGraph subgraph."""
    need_grader = llm.with_structured_output(RetrievalNeed)
    doc_grader = llm.with_structured_output(DocScore)
    strip_grader = llm.with_structured_output(StripFilter)
    query_rewriter = llm.with_structured_output(RewrittenQuery)
    grounding_grader = llm.with_structured_output(GroundingVerdict)
    usefulness_grader = llm.with_structured_output(UsefulnessVerdict)
    web_tool = build_web_search_tool()

    def decide_retrieval(state: RagState, config: RunnableConfig) -> dict:
        prompt = (
            "Decide whether this user query needs document retrieval or external facts.\n"
            "Return false for simple greetings, pure arithmetic, or basic common knowledge.\n\n"
            f"Query: {state['query']}"
        )
        verdict = need_grader.invoke([HumanMessage(content=prompt)], config=config)
        note = f"need_retrieval={verdict.need_retrieval} ({verdict.reason})"
        return {
            "need_retrieval": verdict.need_retrieval,
            "trace_notes": [*state.get("trace_notes", []), note],
        }

    def generate_direct(state: RagState, config: RunnableConfig) -> dict:
        resp = llm.invoke([HumanMessage(content=state["query"])], config=config)
        return {
            "answer": extract_text(resp.content).strip(),
            "verdict": "skipped",
            "used_web_fallback": False,
            "grounding": "not_applicable",
            "useful": True,
            "sources": [],
            "trace_notes": [*state.get("trace_notes", []), "answered_without_retrieval"],
        }

    def hybrid_retrieve_node(state: RagState) -> dict:
        docs = hybrid_retrieve(
            state.get("rewritten_query") or state["query"],
            thread_id=state["thread_id"],
            k=6,
        )
        return {
            "docs": docs,
            "trace_notes": [*state.get("trace_notes", []), f"hybrid_retrieved={len(docs)}"],
        }

    def eval_documents(state: RagState, config: RunnableConfig) -> dict:
        docs = state.get("docs", [])
        if not docs:
            return {
                "doc_scores": [],
                "verdict": "incorrect",
                "trace_notes": [*state.get("trace_notes", []), "no_local_docs->incorrect"],
            }

        scores: list[float] = []
        kept_docs: list[Document] = []
        for doc in docs:
            prompt = (
                "Score how relevant this document chunk is for answering the query (0.0 to 1.0).\n\n"
                f"Query: {state['query']}\n\n"
                f"Chunk:\n{doc.page_content[:1200]}"
            )
            scored = doc_grader.invoke([HumanMessage(content=prompt)], config=config)
            scores.append(float(scored.score))
            if scored.score >= settings.rag_lower_threshold:
                kept_docs.append(doc)

        verdict = classify_verdict(scores)
        return {
            "docs": kept_docs if verdict != "incorrect" else [],
            "doc_scores": scores,
            "verdict": verdict,
            "trace_notes": [
                *state.get("trace_notes", []),
                f"crag_verdict={verdict} max_score={max(scores):.2f}",
            ],
        }

    def rewrite_query(state: RagState, config: RunnableConfig) -> dict:
        prompt = (
            "Rewrite this question into a concise, high-precision web search query.\n\n"
            f"Question: {state['query']}"
        )
        rewritten = query_rewriter.invoke([HumanMessage(content=prompt)], config=config)
        return {
            "rewritten_query": rewritten.query.strip() or state["query"],
            "retries": state.get("retries", 0) + 1,
            "trace_notes": [
                *state.get("trace_notes", []),
                f"rewritten_query={rewritten.query.strip()}",
            ],
        }

    def web_search_node(state: RagState, config: RunnableConfig) -> dict:
        q = state.get("rewritten_query") or state["query"]
        try:
            raw = web_tool.invoke({"query": q}, config=config)
        except Exception:
            raw = web_tool.invoke(q, config=config)
        web_docs = _extract_web_documents(raw, q)
        return {
            "web_docs": web_docs,
            "used_web_fallback": True,
            "trace_notes": [
                *state.get("trace_notes", []),
                f"web_fallback_docs={len(web_docs)}",
            ],
        }

    def refine_knowledge(state: RagState, config: RunnableConfig) -> dict:
        combined_docs = [*state.get("docs", []), *state.get("web_docs", [])]
        if not combined_docs:
            return {
                "refined_strips": [],
                "sources": [],
                "trace_notes": [*state.get("trace_notes", []), "refined_strips=0"],
            }

        all_strips: list[str] = []
        for doc in combined_docs:
            all_strips.extend(split_into_strips(doc.page_content))
        # Cap strips sent to grader to keep latency predictable.
        all_strips = all_strips[:30]

        numbered = "\n".join(f"[{idx}] {s}" for idx, s in enumerate(all_strips))
        prompt = (
            "Select the 0-based indices of strips that directly help answer the query. "
            "Drop boilerplate, navigation text, and unrelated facts.\n\n"
            f"Query: {state['query']}\n\n"
            f"Strips:\n{numbered}"
        )
        filtered = strip_grader.invoke([HumanMessage(content=prompt)], config=config)
        kept = [
            all_strips[i]
            for i in filtered.relevant_indices
            if 0 <= i < len(all_strips)
        ]
        if not kept:
            kept = all_strips[:5]

        return {
            "refined_strips": kept,
            "sources": _summarize_sources(combined_docs),
            "trace_notes": [
                *state.get("trace_notes", []),
                f"refined_strips={len(kept)}/{len(all_strips)}",
            ],
        }

    def generate_answer(state: RagState, config: RunnableConfig) -> dict:
        context = "\n".join(f"- {s}" for s in state.get("refined_strips", []))
        if not context:
            return {
                "answer": "I could not find enough reliable context in the indexed documents or web search to answer this accurately.",
                "trace_notes": [*state.get("trace_notes", []), "empty_refined_context"],
            }

        strict_note = (
            "IMPORTANT: Your previous draft was not fully grounded. Use ONLY facts explicitly stated in the context.\n"
            if state.get("grounding") == "not_supported"
            else ""
        )
        prompt = (
            f"{strict_note}"
            "Answer the question strictly using the verified context below. "
            "If the context lacks a detail, state that clearly instead of guessing.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {state['query']}"
        )
        resp = llm.invoke([HumanMessage(content=prompt)], config=config)
        return {"answer": extract_text(resp.content).strip()}

    def check_grounding(state: RagState, config: RunnableConfig) -> dict:
        context = "\n".join(state.get("refined_strips", []))
        if not context:
            return {"grounding": "not_supported"}

        prompt = (
            "Check whether the answer is strictly supported by the context.\n\n"
            f"Context:\n{context}\n\n"
            f"Answer:\n{state.get('answer', '')}"
        )
        verdict = grounding_grader.invoke([HumanMessage(content=prompt)], config=config)
        return {
            "grounding": verdict.level,
            "trace_notes": [*state.get("trace_notes", []), f"IsSup={verdict.level}"],
        }

    def check_usefulness(state: RagState, config: RunnableConfig) -> dict:
        prompt = (
            "Does this answer actually and usefully resolve the user's question?\n\n"
            f"Question: {state['query']}\n\n"
            f"Answer:\n{state.get('answer', '')}"
        )
        verdict = usefulness_grader.invoke([HumanMessage(content=prompt)], config=config)
        return {
            "useful": verdict.useful,
            "trace_notes": [*state.get("trace_notes", []), f"IsUse={verdict.useful}"],
        }

    def route_need(state: RagState) -> str:
        return "hybrid_retrieve" if state.get("need_retrieval", True) else "generate_direct"

    def route_verdict(state: RagState) -> str:
        return "refine_knowledge" if state.get("verdict") == "correct" else "rewrite_query"

    def route_grounding(state: RagState) -> str:
        if (
            state.get("grounding") == "not_supported"
            and state.get("retries", 0) < settings.rag_max_retries
        ):
            return "generate_answer"
        return "check_usefulness"

    def route_usefulness(state: RagState) -> str:
        if (
            not state.get("useful", True)
            and state.get("retries", 0) < settings.rag_max_retries
        ):
            return "rewrite_query"
        return END

    graph = StateGraph(RagState)
    graph.add_node("decide_retrieval", decide_retrieval)
    graph.add_node("generate_direct", generate_direct)
    graph.add_node("hybrid_retrieve", hybrid_retrieve_node)
    graph.add_node("eval_documents", eval_documents)
    graph.add_node("rewrite_query", rewrite_query)
    graph.add_node("web_search", web_search_node)
    graph.add_node("refine_knowledge", refine_knowledge)
    graph.add_node("generate_answer", generate_answer)
    graph.add_node("check_grounding", check_grounding)
    graph.add_node("check_usefulness", check_usefulness)

    graph.add_edge(START, "decide_retrieval")
    graph.add_conditional_edges(
        "decide_retrieval",
        route_need,
        {"hybrid_retrieve": "hybrid_retrieve", "generate_direct": "generate_direct"},
    )
    graph.add_edge("generate_direct", END)
    graph.add_edge("hybrid_retrieve", "eval_documents")
    graph.add_conditional_edges(
        "eval_documents",
        route_verdict,
        {"refine_knowledge": "refine_knowledge", "rewrite_query": "rewrite_query"},
    )
    graph.add_edge("rewrite_query", "web_search")
    graph.add_edge("web_search", "refine_knowledge")
    graph.add_edge("refine_knowledge", "generate_answer")
    graph.add_edge("generate_answer", "check_grounding")
    graph.add_conditional_edges(
        "check_grounding",
        route_grounding,
        {"generate_answer": "generate_answer", "check_usefulness": "check_usefulness"},
    )
    graph.add_conditional_edges(
        "check_usefulness",
        route_usefulness,
        {"rewrite_query": "rewrite_query", END: END},
    )

    return graph.compile()


def build_rag_tool(llm) -> BaseTool:
    """Create a `rag_tool` wrapping the CRAG + Self-RAG subgraph."""
    rag_graph = build_rag_subgraph(llm)

    @tool
    def rag_tool(query: str, config: RunnableConfig) -> dict[str, Any]:
        """Search and verify answers from this chat's uploaded documents and URLs.

        Uses hybrid BM25 + FAISS search with CRAG grading, knowledge refinement,
        optional web fallback, and Self-RAG grounding/usefulness checks.
        """
        thread_id = ""
        if config and isinstance(config, dict):
            thread_id = str(config.get("configurable", {}).get("thread_id", ""))

        final_state = rag_graph.invoke(
            {
                "query": query,
                "thread_id": thread_id,
                "retries": 0,
                "used_web_fallback": False,
                "web_docs": [],
                "trace_notes": [],
            },
            config=config,
        )
        return {
            "answer": final_state.get("answer", ""),
            "verdict": final_state.get("verdict", "incorrect"),
            "used_web_fallback": bool(final_state.get("used_web_fallback", False)),
            "grounding": final_state.get("grounding", "not_applicable"),
            "useful": bool(final_state.get("useful", True)),
            "sources": final_state.get("sources", []),
            "trace_notes": final_state.get("trace_notes", []),
        }

    return rag_tool
