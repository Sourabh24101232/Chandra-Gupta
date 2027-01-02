import pytest
from langchain_core.documents import Document

from chandra_gupta.rag.pipeline import classify_verdict, split_into_strips
from chandra_gupta.rag.store import reciprocal_rank_fusion, validate_public_url


def test_reciprocal_rank_fusion_deduplicates_and_promotes_overlap():
    d1 = Document(page_content="shared doc", metadata={"source": "a.md"})
    d2 = Document(page_content="dense only", metadata={"source": "b.md"})
    d3 = Document(page_content="sparse only", metadata={"source": "c.md"})

    fused = reciprocal_rank_fusion([d2, d1], [d1, d3], k=60, top_k=3)
    assert [d.page_content for d in fused] == ["shared doc", "dense only", "sparse only"]


@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///etc/passwd",
        "http://127.0.0.1/admin",
        "http://localhost:8000/health",
        "http://192.168.1.10/internal",
        "ftp://example.com/file",
    ],
)
def test_validate_public_url_blocks_ssrf(bad_url):
    with pytest.raises(ValueError):
        validate_public_url(bad_url)


def test_classify_verdict_thresholds():
    assert classify_verdict([], upper=0.7, lower=0.3) == "incorrect"
    assert classify_verdict([0.85, 0.2], upper=0.7, lower=0.3) == "correct"
    assert classify_verdict([0.5, 0.1], upper=0.7, lower=0.3) == "ambiguous"
    assert classify_verdict([0.2, 0.1], upper=0.7, lower=0.3) == "incorrect"


def test_split_into_strips():
    text = "Short. This is a meaningful sentence about CRAG thresholds. Another useful strip follows!"
    strips = split_into_strips(text, min_len=20)
    assert len(strips) == 2
    assert strips[0].startswith("This is a meaningful")
