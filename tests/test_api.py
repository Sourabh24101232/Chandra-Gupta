import json
from unittest.mock import patch

from fastapi.testclient import TestClient

import api
import engine


def _parse_sse(body: str) -> list[dict]:
    events = []
    for block in body.strip().split("\n\n"):
        if block.startswith("data: "):
            events.append(json.loads(block[6:]))
    return events


def test_api_smoke_health_sse_and_validation():
    async def fake_init():
        pass

    async def fake_chat(msg, thread_id="t1", user_id="u1"):
        yield ("tool_start", "calculator")
        yield ("tool_end", "calculator")
        yield ("token", "42")

    async def fake_resume(thread_id, action, reason="", user_id="u1"):
        yield ("token", f"resumed:{action}")

    with (
        patch.object(engine, "ainitialize_backend", fake_init),
        patch.object(engine, "shutdown_backend", lambda: None),
        patch.object(
            engine,
            "get_persistence_status",
            lambda: {"backend": "sqlite", "ltm_enabled": False, "error": ""},
        ),
        patch.object(engine, "get_mcp_status", lambda: []),
        patch.object(
            engine,
            "get_tracing_status",
            lambda: {"enabled": False, "project": "chandra-gupta"},
        ),
        patch.object(engine, "astream_chat_events", fake_chat),
        patch.object(engine, "aresume_approval_events", fake_resume),
        TestClient(api.app) as client,
    ):
        assert len(client.get("/openapi.json").json()["paths"]) == 14

        health = client.get("/health")
        assert health.status_code == 200
        assert "google_api_key" not in health.text.lower()
        assert "postgres_uri" not in health.text.lower()

        stream_res = client.post(
            "/chat/stream",
            json={"message": "hi", "thread_id": "t1", "user_id": "alice"},
        )
        assert stream_res.status_code == 200
        assert "text/event-stream" in stream_res.headers["content-type"]
        events = _parse_sse(stream_res.text)
        assert [e["type"] for e in events] == ["tool_start", "tool_end", "token", "done"]

        resume_res = client.post(
            "/approvals/t1/resume",
            json={"action": "approve", "reason": "", "user_id": "alice"},
        )
        assert _parse_sse(resume_res.text)[0] == {"type": "token", "data": "resumed:approve"}

        assert (
            client.post(
                "/ingest/url",
                json={"url": "http://127.0.0.1/secret", "thread_id": "t1"},
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/ingest/file",
                data={"thread_id": "t1"},
                files={"file": ("bad.exe", b"MZ", "application/octet-stream")},
            ).status_code
            == 400
        )
        oversized = b"x" * (api.settings.max_upload_mb * 1024 * 1024 + 5)
        assert (
            client.post(
                "/ingest/file",
                data={"thread_id": "t1"},
                files={"file": ("big.txt", oversized, "text/plain")},
            ).status_code
            == 413
        )
        assert (
            client.post(
                "/youtube/notes",
                json={"url": "https://example.com/nope", "thread_id": "t1"},
            ).status_code
            == 400
        )
