import pytest

from chandra_gupta.rag.youtube import (
    chunk_transcript,
    extract_video_id,
    format_timestamp,
)


@pytest.mark.parametrize(
    "url",
    [
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://youtu.be/dQw4w9WgXcQ",
        "https://www.youtube.com/shorts/dQw4w9WgXcQ",
        "https://www.youtube.com/embed/dQw4w9WgXcQ",
    ],
)
def test_extract_video_id_formats(url):
    assert extract_video_id(url) == "dQw4w9WgXcQ"


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "https://example.com/watch?v=dQw4w9WgXcQ",
        "https://www.youtube.com/watch?v=short",
    ],
)
def test_extract_video_id_rejects_invalid(bad_url):
    with pytest.raises(ValueError):
        extract_video_id(bad_url)


def test_format_timestamp():
    assert format_timestamp(0) == "[00:00]"
    assert format_timestamp(65) == "[01:05]"
    assert format_timestamp(3723) == "[01:02:03]"


def test_chunk_transcript_splits_with_overlap():
    segments = [
        {"start": i * 10, "duration": 10, "text": f"Segment {i} " + ("x" * 60)}
        for i in range(10)
    ]
    chunks = chunk_transcript(segments, max_chars=220, overlap_chars=80)
    assert len(chunks) > 1
    assert "[00:00]" in chunks[0]
    assert "Segment 9" in chunks[-1]
