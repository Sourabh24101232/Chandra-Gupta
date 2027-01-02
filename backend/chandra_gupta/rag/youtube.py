"""YouTube transcript fetching and Map-Reduce detailed notes pipeline (Stage 10)."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any, Literal
from urllib.parse import parse_qs, urlparse

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, tool
from langsmith import traceable

from chandra_gupta.core.message_utils import extract_text

NoteStyle = Literal["detailed", "exam_prep", "executive"]

_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "www.youtu.be",
    "youtube-nocookie.com",
    "www.youtube-nocookie.com",
}

_STYLE_GUIDANCE: dict[str, str] = {
    "detailed": (
        "Produce thorough, well-structured study notes preserving technical depth, "
        "definitions, examples, code/formulas, and exact timestamps."
    ),
    "exam_prep": (
        "Produce crisp exam-revision notes highlighting high-yield definitions, "
        "comparisons, formulas, common pitfalls, and practice questions with answers."
    ),
    "executive": (
        "Produce concise, high-signal executive notes focused on core arguments, "
        "key metrics/facts, decisions, and actionable takeaways."
    ),
}


def extract_video_id(url: str) -> str:
    """Extract the 11-character YouTube video ID from common YouTube URL formats."""
    cleaned = (url or "").strip()
    if not cleaned:
        raise ValueError("Please provide a YouTube URL.")

    parsed = urlparse(cleaned)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in {"http", "https"} or host not in _YOUTUBE_HOSTS:
        raise ValueError("Invalid URL. Please provide a valid YouTube video link.")

    video_id = ""
    path_parts = [part for part in parsed.path.split("/") if part]

    if "youtu.be" in host:
        video_id = path_parts[0] if path_parts else ""
    elif path_parts and path_parts[0] in {"shorts", "embed", "live", "v"}:
        video_id = path_parts[1] if len(path_parts) > 1 else ""
    else:
        query_v = parse_qs(parsed.query).get("v", [])
        video_id = query_v[0] if query_v else ""

    if not _VIDEO_ID_RE.match(video_id):
        raise ValueError(f"Could not extract a valid YouTube video ID from '{cleaned}'.")
    return video_id


def format_timestamp(seconds: float) -> str:
    """Format seconds into `[MM:SS]` or `[HH:MM:SS]`."""
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"[{hours:02d}:{minutes:02d}:{secs:02d}]"
    return f"[{minutes:02d}:{secs:02d}]"


def _normalize_segments(raw_segments: Any) -> list[dict[str, Any]]:
    """Normalize v1.x snippet objects and v0.x dicts into plain segment dicts."""
    normalized: list[dict[str, Any]] = []
    for seg in raw_segments:
        if isinstance(seg, dict):
            text = str(seg.get("text", "")).strip()
            start = float(seg.get("start", 0.0))
            duration = float(seg.get("duration", 0.0))
        else:
            text = str(getattr(seg, "text", "")).strip()
            start = float(getattr(seg, "start", 0.0))
            duration = float(getattr(seg, "duration", 0.0))
        if text:
            normalized.append(
                {
                    "text": " ".join(text.split()),
                    "start": start,
                    "duration": duration,
                }
            )
    return normalized


def fetch_transcript(
    video_id: str,
    preferred_langs: tuple[str, ...] = ("en", "hi"),
) -> list[dict[str, Any]]:
    """Fetch public YouTube captions (compatible with youtube-transcript-api v1.x & v0.x)."""
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except ImportError as exc:
        raise ValueError(
            "youtube-transcript-api is not installed. Run: pip install youtube-transcript-api"
        ) from exc

    try:
        # v1.x instance API: YouTubeTranscriptApi().fetch(video_id, languages=...)
        api = YouTubeTranscriptApi()
        if hasattr(api, "fetch"):
            try:
                raw = api.fetch(video_id, languages=list(preferred_langs))
            except Exception:
                # Fallback to any available language if preferred languages aren't present.
                transcript_list = api.list(video_id)
                first = next(iter(transcript_list), None)
                if first is None:
                    raise ValueError("No transcripts are available for this video.")
                raw = first.fetch()
        else:
            raw = YouTubeTranscriptApi.get_transcript(
                video_id, languages=list(preferred_langs)
            )
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(
            f"Could not fetch transcript for video '{video_id}'. "
            f"Captions may be disabled or unavailable ({exc})."
        ) from exc

    segments = _normalize_segments(raw)
    if not segments:
        raise ValueError(f"Transcript for video '{video_id}' is empty.")
    return segments


def format_transcript_lines(segments: list[dict[str, Any]]) -> list[str]:
    """Convert normalized transcript segments into `[MM:SS] text` lines."""
    return [f"{format_timestamp(seg['start'])} {seg['text']}" for seg in segments]


def chunk_transcript(
    segments: list[dict[str, Any]],
    max_chars: int = 8000,
    overlap_chars: int = 400,
) -> list[str]:
    """Split timestamped transcript segments into overlapping text windows."""
    lines = format_transcript_lines(segments)
    if not lines:
        return []

    chunks: list[str] = []
    current_lines: list[str] = []
    current_len = 0

    for line in lines:
        line_len = len(line) + 1
        if current_lines and current_len + line_len > max_chars:
            chunks.append("\n".join(current_lines))
            # Retain trailing lines up to overlap_chars to keep boundary context.
            overlap_lines: list[str] = []
            overlap_len = 0
            for prev in reversed(current_lines):
                if overlap_len + len(prev) + 1 > overlap_chars and overlap_lines:
                    break
                overlap_lines.append(prev)
                overlap_len += len(prev) + 1
            current_lines = list(reversed(overlap_lines))
            current_len = overlap_len

        current_lines.append(line)
        current_len += line_len

    if current_lines:
        chunks.append("\n".join(current_lines))
    return chunks


def _final_notes_structure(style_note: str) -> str:
    return (
        f"{style_note}\n"
        "Format the final output in clean Markdown with these exact sections:\n"
        "1. ## TL;DR Summary\n"
        "2. ## Key Concepts & Definitions\n"
        "3. ## Detailed Section-by-Section Notes (include `[MM:SS]` or `[HH:MM:SS]` timestamps)\n"
        "4. ## Examples, Code / Formulas & Actionable Takeaways\n"
        "5. ## Quick Review / Self-Test Questions"
    )


@traceable(name="generate_youtube_notes")
def generate_notes(
    url: str,
    llm,
    *,
    style: NoteStyle = "detailed",
    preferred_langs: tuple[str, ...] = ("en", "hi"),
    max_chars: int = 8000,
    overlap_chars: int = 400,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Fetch a YouTube transcript and synthesize structured Markdown notes."""
    video_id = extract_video_id(url)
    segments = fetch_transcript(video_id, preferred_langs=preferred_langs)
    chunks = chunk_transcript(
        segments, max_chars=max_chars, overlap_chars=overlap_chars
    )

    last_seg = segments[-1]
    duration_sec = last_seg["start"] + last_seg.get("duration", 0.0)
    duration_label = format_timestamp(duration_sec).strip("[]")
    transcript_text = "\n".join(format_transcript_lines(segments))
    style_note = _STYLE_GUIDANCE.get(style, _STYLE_GUIDANCE["detailed"])

    if len(chunks) == 1:
        prompt = (
            "Create complete, accurate Markdown notes from this timestamped YouTube transcript.\n"
            "Do not invent facts not present in the transcript.\n\n"
            f"{_final_notes_structure(style_note)}\n\n"
            f"Video URL: {url}\n\n"
            f"Transcript:\n{chunks[0]}"
        )
        resp = llm.invoke([HumanMessage(content=prompt)], config=config)
        notes_markdown = extract_text(resp.content).strip()
    else:
        # Map step: extract rich, faithful section notes for every window.
        partial_notes: list[str] = []
        total = len(chunks)
        for idx, chunk in enumerate(chunks, start=1):
            map_prompt = (
                f"You are processing part {idx} of {total} of a timestamped YouTube transcript.\n"
                "Extract detailed, faithful notes from ONLY this part: keep key terms, definitions, "
                "examples, code/formulas, arguments, and exact `[MM:SS]`/`[HH:MM:SS]` timestamps.\n"
                "Do not add fluff or invent facts.\n\n"
                f"Transcript part {idx}/{total}:\n{chunk}"
            )
            part_resp = llm.invoke([HumanMessage(content=map_prompt)], config=config)
            partial_notes.append(
                f"### Part {idx}/{total}\n{extract_text(part_resp.content).strip()}"
            )

        # Reduce step: merge and deduplicate all section notes into one document.
        combined = "\n\n".join(partial_notes)
        reduce_prompt = (
            "Merge and deduplicate the partial video notes below into ONE cohesive, complete "
            "Markdown study guide covering the entire video from start to finish.\n"
            "Preserve all technical details and timestamps.\n\n"
            f"{_final_notes_structure(style_note)}\n\n"
            f"Video URL: {url}\n\n"
            f"Partial Notes:\n{combined}"
        )
        final_resp = llm.invoke([HumanMessage(content=reduce_prompt)], config=config)
        notes_markdown = extract_text(final_resp.content).strip()

    return {
        "video_id": video_id,
        "url": url.strip(),
        "duration_label": duration_label,
        "chunk_count": len(chunks),
        "style": style,
        "transcript_text": transcript_text,
        "notes_markdown": notes_markdown,
    }


def build_youtube_notes_tool(
    llm,
    *,
    index_transcript_callback: Callable[..., dict[str, Any]] | None = None,
) -> BaseTool:
    """Create `youtube_notes_tool` with optional automatic RAG indexing."""

    @tool
    def youtube_notes_tool(
        url: str,
        config: RunnableConfig,
        index_for_qa: bool = True,
        style: NoteStyle = "detailed",
    ) -> dict[str, Any]:
        """Generate complete detailed Markdown notes from a YouTube video URL.

        Fetches the video transcript with timestamps, summarizes long videos using
        Map-Reduce, and optionally indexes the transcript into this chat's knowledge
        base for follow-up RAG Q&A.
        """
        result = generate_notes(url, llm, style=style, config=config)

        indexed_summary = None
        thread_id = ""
        if config and isinstance(config, dict):
            thread_id = str(config.get("configurable", {}).get("thread_id", ""))

        if index_for_qa and thread_id and index_transcript_callback is not None:
            doc = Document(
                page_content=result["transcript_text"],
                metadata={
                    "source": result["url"],
                    "source_type": "youtube",
                    "video_id": result["video_id"],
                },
            )
            indexed_summary = index_transcript_callback(
                [doc],
                thread_id=thread_id,
                source_name=f"youtube:{result['video_id']}",
                source_type="youtube",
            )

        return {
            "video_id": result["video_id"],
            "url": result["url"],
            "duration_label": result["duration_label"],
            "chunk_count": result["chunk_count"],
            "indexed_for_qa": indexed_summary is not None,
            "indexed_chunks": indexed_summary["chunk_count"] if indexed_summary else 0,
            "notes_markdown": result["notes_markdown"],
        }

    return youtube_notes_tool
