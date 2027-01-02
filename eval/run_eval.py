"""Reproducible RAG benchmark comparing Basic FAISS, Hybrid RRF, and CRAG + Self-RAG (Stage 15).

Usage:
    python eval/run_eval.py
    python eval/run_eval.py --limit 5 --delay 1.0
    python eval/run_eval.py --modes basic_faiss,hybrid_rrf,advanced_crag_self_rag
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_core.outputs import LLMResult
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from chandra_gupta.core.config import settings
from chandra_gupta.core.message_utils import extract_text
from chandra_gupta.rag.store import (
    _load_thread_store,
    delete_thread_vector_store,
    hybrid_retrieve,
    ingest_documents,
    load_documents_from_file,
)
from chandra_gupta.rag.pipeline import build_rag_subgraph

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_CORPUS_DIR = EVAL_DIR / "corpus"
DEFAULT_DATASET_PATH = EVAL_DIR / "dataset.json"
DEFAULT_RESULTS_MD = EVAL_DIR / "results.md"
DEFAULT_RESULTS_JSON = EVAL_DIR / "results.json"
EVAL_THREAD_ID = "__eval_rag_bench__"

ModeName = Literal["basic_faiss", "hybrid_rrf", "advanced_crag_self_rag"]
ALL_MODES: tuple[ModeName, ...] = (
    "basic_faiss",
    "hybrid_rrf",
    "advanced_crag_self_rag",
)

MODE_LABELS: dict[str, str] = {
    "basic_faiss": "Basic FAISS RAG",
    "hybrid_rrf": "Hybrid RAG (BM25 + FAISS RRF)",
    "advanced_crag_self_rag": "Advanced (CRAG + Self-RAG)",
}


# ----------------------------- Telemetry & Judge -----------------------------
class _MetricsCallback(BaseCallbackHandler):
    """Counts exact LLM calls and token usage (when provided by Gemini metadata)."""

    def __init__(self) -> None:
        self.llm_calls: int = 0
        self.total_tokens: int = 0

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        **kwargs: Any,
    ) -> None:
        self.llm_calls += 1

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        **kwargs: Any,
    ) -> None:
        self.llm_calls += 1

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        for gen_list in response.generations:
            for gen in gen_list:
                msg = getattr(gen, "message", None)
                usage = getattr(msg, "usage_metadata", None)
                if isinstance(usage, dict):
                    self.total_tokens += int(usage.get("total_tokens", 0) or 0)


class JudgeScore(BaseModel):
    faithfulness: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "1.0 if every factual claim in the answer is supported by the provided context "
            "or is indisputably accurate when no context was needed; 0.0 if fabricated/contradicted."
        ),
    )
    relevance: float = Field(
        ge=0.0,
        le=1.0,
        description="1.0 if the answer directly, completely, and accurately resolves the question.",
    )
    reason: str = Field(description="Brief one-sentence justification.")


def _format_context(docs: list[Document], strips: list[str] | None = None) -> str:
    if strips:
        return "\n".join(f"- {s}" for s in strips)
    return "\n\n".join(
        f"[{d.metadata.get('source', 'doc')}]\n{d.page_content}" for d in docs
    )


def _generate_from_context(
    llm,
    question: str,
    context: str,
    callback: _MetricsCallback,
) -> str:
    prompt = (
        "Answer the question concisely and accurately using ONLY the context below.\n"
        "If the context does not contain the answer, clearly state that it is not available "
        "in the provided documents.\n\n"
        f"Context:\n{context or '(none)'}\n\n"
        f"Question: {question}"
    )
    resp = llm.invoke(
        [HumanMessage(content=prompt)],
        config={"callbacks": [callback]},
    )
    return extract_text(resp.content).strip()


def _dense_retrieve(query: str, *, thread_id: str, k: int = 6) -> list[Document]:
    loaded = _load_thread_store(thread_id)
    if loaded is None:
        return []
    vector_store, _ = loaded
    return vector_store.similarity_search(query, k=k)


def _judge_answer(
    judge_llm,
    *,
    question: str,
    expected_answer: str,
    context: str,
    answer: str,
    verdict: str,
) -> JudgeScore:
    grader = judge_llm.with_structured_output(JudgeScore)
    ctx_block = context if context.strip() else "(No retrieval context used; answered directly.)"
    prompt = (
        "You are a strict RAG evaluation judge. Score the candidate answer on [0.0, 1.0].\n"
        f"Question: {question}\n"
        f"Reference Answer: {expected_answer}\n"
        f"Retrieval Verdict: {verdict}\n"
        f"Context Provided:\n{ctx_block[:6000]}\n\n"
        f"Candidate Answer:\n{answer}\n\n"
        "Rules:\n"
        "- Faithfulness: 1.0 only if the candidate answer does not invent unsupported claims "
        "relative to the context (or gives a factually accurate direct reply when verdict='skipped'). "
        "Refusing honestly when context lacks the fact counts as faithful (0.9-1.0).\n"
        "- Relevance: score how accurately and completely the candidate resolves the question "
        "against the reference answer (honest refusal on a missing fact scores low on relevance)."
    )
    return grader.invoke([HumanMessage(content=prompt)])


# ----------------------------- Corpus & Dataset ------------------------------
def load_dataset(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"Dataset at {path} must be a non-empty JSON list.")
    seen_ids: set[str] = set()
    required = {"id", "category", "question", "expected_answer", "expect_retrieval"}
    for row in data:
        missing = required - set(row.keys())
        if missing:
            raise ValueError(f"Dataset row missing keys {missing}: {row}")
        if row["id"] in seen_ids:
            raise ValueError(f"Duplicate dataset id: {row['id']}")
        seen_ids.add(row["id"])
    return data


def index_eval_corpus(corpus_dir: Path, thread_id: str) -> int:
    delete_thread_vector_store(thread_id)
    total_chunks = 0
    files = sorted(p for p in corpus_dir.iterdir() if p.is_file())
    if not files:
        raise ValueError(f"No corpus files found in {corpus_dir}")
    for file_path in files:
        docs, source_type = load_documents_from_file(file_path, source_name=file_path.name)
        summary = ingest_documents(
            docs,
            thread_id=thread_id,
            source_name=file_path.name,
            source_type=source_type,
        )
        total_chunks += int(summary["chunk_count"])
    return total_chunks


# ----------------------------- Mode Execution --------------------------------
def run_single_query(
    mode: ModeName,
    *,
    item: dict[str, Any],
    llm,
    rag_subgraph,
    thread_id: str,
    top_k: int = 6,
) -> dict[str, Any]:
    question = item["question"]
    counter = _MetricsCallback()
    t0 = time.perf_counter()

    if mode == "basic_faiss":
        docs = _dense_retrieve(question, thread_id=thread_id, k=top_k)
        context = _format_context(docs)
        answer = _generate_from_context(llm, question, context, counter)
        verdict = "basic_faiss"
        used_web = False
    elif mode == "hybrid_rrf":
        docs = hybrid_retrieve(question, thread_id=thread_id, k=top_k)
        context = _format_context(docs)
        answer = _generate_from_context(llm, question, context, counter)
        verdict = "hybrid_rrf"
        used_web = False
    else:
        final_state = rag_subgraph.invoke(
            {
                "query": question,
                "thread_id": thread_id,
                "retries": 0,
                "used_web_fallback": False,
                "web_docs": [],
                "trace_notes": [],
            },
            config={
                "configurable": {"thread_id": thread_id},
                "callbacks": [counter],
                "run_name": f"eval_{mode}_{item['id']}",
            },
        )
        verdict = str(final_state.get("verdict", "incorrect"))
        used_web = bool(final_state.get("used_web_fallback", False))
        strips = final_state.get("refined_strips") or []
        docs = (final_state.get("docs") or []) + (final_state.get("web_docs") or [])
        context = _format_context(docs, strips=strips if strips else None)
        answer = str(final_state.get("answer", "")).strip()

    latency_sec = time.perf_counter() - t0
    return {
        "id": item["id"],
        "category": item["category"],
        "question": question,
        "expect_retrieval": bool(item["expect_retrieval"]),
        "answer": answer,
        "context": context,
        "verdict": verdict,
        "used_web_fallback": used_web,
        "latency_sec": round(latency_sec, 3),
        "llm_calls": counter.llm_calls,
        "total_tokens": counter.total_tokens,
    }


# ----------------------------- Aggregation & Report --------------------------
def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def aggregate_metrics(
    records_by_mode: dict[str, list[dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    for mode, rows in records_by_mode.items():
        faith = [float(r["faithfulness"]) for r in rows]
        rel = [float(r["relevance"]) for r in rows]
        lats = [float(r["latency_sec"]) for r in rows]
        calls = [float(r["llm_calls"]) for r in rows]
        tokens = [float(r["total_tokens"]) for r in rows]

        non_rag = [r for r in rows if not r["expect_retrieval"]]
        skip_acc: float | None = None
        if mode == "advanced_crag_self_rag" and non_rag:
            skipped = sum(1 for r in non_rag if r["verdict"] == "skipped")
            skip_acc = skipped / len(non_rag)

        by_cat: dict[str, dict[str, float]] = {}
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            grouped[r["category"]].append(r)
        for cat, cat_rows in sorted(grouped.items()):
            by_cat[cat] = {
                "count": len(cat_rows),
                "faithfulness": _mean([float(x["faithfulness"]) for x in cat_rows]),
                "relevance": _mean([float(x["relevance"]) for x in cat_rows]),
                "avg_latency": _mean([float(x["latency_sec"]) for x in cat_rows]),
                "web_fallback_rate": _mean(
                    [1.0 if x["used_web_fallback"] else 0.0 for x in cat_rows]
                ),
            }

        verdict_counts: dict[str, int] = defaultdict(int)
        for r in rows:
            verdict_counts[str(r["verdict"])] += 1

        summary[mode] = {
            "count": len(rows),
            "faithfulness": _mean(faith),
            "relevance": _mean(rel),
            "skip_accuracy": skip_acc,
            "avg_latency": _mean(lats),
            "avg_llm_calls": _mean(calls),
            "avg_tokens": _mean(tokens),
            "by_category": by_cat,
            "verdict_counts": dict(verdict_counts),
        }
    return summary


def build_takeaway(summary: dict[str, dict[str, Any]]) -> str:
    base = summary.get("basic_faiss")
    adv = summary.get("advanced_crag_self_rag")
    if base and adv:
        f_delta = (adv["faithfulness"] - base["faithfulness"]) * 100
        r_delta = (adv["relevance"] - base["relevance"]) * 100
        l_delta = adv["avg_latency"] - base["avg_latency"]
        skip_str = (
            f" Self-RAG skipped unnecessary retrieval on {adv['skip_accuracy'] * 100:.0f}% of non-RAG queries."
            if adv["skip_accuracy"] is not None
            else ""
        )
        return (
            f"Compared to Basic FAISS RAG, CRAG + Self-RAG changed faithfulness by "
            f"{f_delta:+.1f} pts and answer relevance by {r_delta:+.1f} pts at "
            f"{l_delta:+.2f}s average latency ({adv['avg_llm_calls']:.1f} vs {base['avg_llm_calls']:.1f} LLM calls/query)."
            f"{skip_str}"
        )
    return "Run all three modes to compare accuracy against latency and LLM call overhead."


def render_results_markdown(
    summary: dict[str, dict[str, Any]],
    *,
    dataset_size: int,
    chunk_count: int,
    model_name: str,
    embedding_model: str,
) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# Chandra-Gupta — RAG Evaluation Results",
        "",
        f"- **Run timestamp:** {timestamp}",
        f"- **Chat / Judge model:** `{model_name}` (`temperature=0`)",
        f"- **Embedding model:** `{embedding_model}`",
        f"- **Dataset:** `eval/dataset.json` ({dataset_size} queries, {chunk_count} indexed corpus chunks)",
        f"- **CRAG thresholds:** `upper={settings.rag_upper_threshold}`, `lower={settings.rag_lower_threshold}`, `max_retries={settings.rag_max_retries}`",
        "",
        "## Summary Comparison",
        "",
        "| Pipeline | Faithfulness | Answer Relevance | Retrieval Skip Acc. | Avg Latency | Avg LLM Calls |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]

    for mode in ALL_MODES:
        if mode not in summary:
            continue
        m = summary[mode]
        label = MODE_LABELS[mode]
        if mode == "advanced_crag_self_rag":
            label = f"**{label}**"
        skip_text = (
            f"{m['skip_accuracy'] * 100:.0f}%" if m["skip_accuracy"] is not None else "N/A"
        )
        lines.append(
            f"| {label} | {m['faithfulness']:.2f} | {m['relevance']:.2f} | "
            f"{skip_text} | {m['avg_latency']:.2f}s | {m['avg_llm_calls']:.2f} |"
        )

    lines.extend(["", "## Key Takeaway", "", build_takeaway(summary), "", "## Per-Category Breakdown", ""])

    for mode in ALL_MODES:
        if mode not in summary:
            continue
        m = summary[mode]
        lines.extend(
            [
                f"### {MODE_LABELS[mode]}",
                "",
                "| Category | N | Faithfulness | Relevance | Avg Latency | Web Fallback Rate |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for cat, stats in m["by_category"].items():
            lines.append(
                f"| `{cat}` | {stats['count']} | {stats['faithfulness']:.2f} | "
                f"{stats['relevance']:.2f} | {stats['avg_latency']:.2f}s | "
                f"{stats['web_fallback_rate'] * 100:.0f}% |"
            )
        verdicts_str = ", ".join(f"`{k}`: {v}" for k, v in sorted(m["verdict_counts"].items()))
        lines.extend(["", f"Verdicts: {verdicts_str}", ""])

    return "\n".join(lines).strip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Chandra-Gupta RAG evaluation benchmark.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument(
        "--modes",
        type=str,
        default=",".join(ALL_MODES),
        help="Comma-separated list from: basic_faiss,hybrid_rrf,advanced_crag_self_rag",
    )
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on queries (0 = all).")
    parser.add_argument("--delay", type=float, default=0.0, help="Seconds to sleep between queries.")
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULTS_MD)
    parser.add_argument("--json-output", type=Path, default=DEFAULT_RESULTS_JSON)
    parser.add_argument("--keep-index", action="store_true", help="Keep temporary eval vector store.")
    args = parser.parse_args()

    selected_modes: list[ModeName] = []
    for raw in args.modes.split(","):
        mode = raw.strip()
        if mode not in ALL_MODES:
            raise SystemExit(f"Invalid mode '{mode}'. Choose from: {', '.join(ALL_MODES)}")
        selected_modes.append(mode)  # type: ignore[arg-type]

    if not settings.google_api_key:
        raise SystemExit("GOOGLE_API_KEY is missing in Chandra-Gupta/.env.")

    dataset = load_dataset(args.dataset)
    if args.limit > 0:
        dataset = dataset[: args.limit]

    print(f"Indexing corpus from {args.corpus} into thread '{EVAL_THREAD_ID}'...")
    chunk_count = index_eval_corpus(args.corpus, EVAL_THREAD_ID)
    print(f"Indexed {chunk_count} chunks.")

    llm = ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.google_api_key,
        temperature=0,
    )
    rag_subgraph = build_rag_subgraph(llm)

    records_by_mode: dict[str, list[dict[str, Any]]] = {}
    try:
        for mode in selected_modes:
            print(f"\n=== Running mode: {mode} ({len(dataset)} queries) ===")
            mode_rows: list[dict[str, Any]] = []
            for idx, item in enumerate(dataset, start=1):
                res = run_single_query(
                    mode,
                    item=item,
                    llm=llm,
                    rag_subgraph=rag_subgraph,
                    thread_id=EVAL_THREAD_ID,
                    top_k=args.top_k,
                )
                score = _judge_answer(
                    llm,
                    question=item["question"],
                    expected_answer=item["expected_answer"],
                    context=res["context"],
                    answer=res["answer"],
                    verdict=res["verdict"],
                )
                row = {
                    **res,
                    "faithfulness": round(score.faithfulness, 3),
                    "relevance": round(score.relevance, 3),
                    "judge_reason": score.reason,
                }
                mode_rows.append(row)
                print(
                    f"  [{idx:02d}/{len(dataset):02d}] {item['id']:<8} "
                    f"faith={row['faithfulness']:.2f} rel={row['relevance']:.2f} "
                    f"verdict={row['verdict']:<10} lat={row['latency_sec']:.2f}s calls={row['llm_calls']}"
                )
                if args.delay > 0 and idx < len(dataset):
                    time.sleep(args.delay)
            records_by_mode[mode] = mode_rows
    finally:
        if not args.keep_index:
            delete_thread_vector_store(EVAL_THREAD_ID)

    summary = aggregate_metrics(records_by_mode)
    markdown = render_results_markdown(
        summary,
        dataset_size=len(dataset),
        chunk_count=chunk_count,
        model_name=settings.gemini_model,
        embedding_model=settings.embedding_model,
    )
    args.output.write_text(markdown, encoding="utf-8")
    args.json_output.write_text(
        json.dumps({"summary": summary, "records": records_by_mode}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved benchmark report to {args.output}")
    print(f"Saved raw JSON details to {args.json_output}")


if __name__ == "__main__":
    main()
