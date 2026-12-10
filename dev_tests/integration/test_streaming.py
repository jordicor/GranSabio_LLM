"""
Integration tests for SSE streaming endpoints.

Tests the Server-Sent Events (SSE) streaming functionality:
- Content streaming by session (including cancelled sessions and retired route)
- Phase-specific streaming (generation, QA, preflight, Gran Sabio)
- Project-level unified streaming and phase filtering
"""

import asyncio
from typing import Any
from unittest.mock import Mock
from uuid import uuid4

import httpx
import pytest

import json_utils as json
from content_events import ContentStatus, SessionPhase
from core.app_state import active_sessions, publish_project_phase_chunk
from core.cancellation import cancellation_registry
from models import GenerationStatus
from services.project_stream import VALID_PHASES

# Note: Fixtures inherited from conftest.py:
# - bypass_ip_filter (autouse)
# - base_test_client


def _parse_sse_events(body: str) -> list[dict[str, Any]]:
    """Decode JSON payloads from SSE ``data:`` lines."""
    return [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]


async def _project_events(project_id: str, *, phases: str | None = None) -> list[dict[str, Any]]:
    """Publish a finite sequence after the real HTTP stream sends its greeting."""
    from main import app

    epoch = await cancellation_registry.begin_project_admission(project_id)

    async def app_with_samples(scope, receive, send):
        published = False

        async def send_then_publish(message):
            nonlocal published
            await send(message)
            if published or not message.get("body"):
                return
            published = True
            for phase in ("preflight", "generation"):
                await publish_project_phase_chunk(
                    project_id, phase, f"{phase} sample", project_epoch=epoch,
                    content_status=ContentStatus.DRAFT, end_stream=phase == "generation",
                )

        await app(scope, receive, send_then_publish)

    try:
        transport = httpx.ASGITransport(app=app_with_samples)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            params = {"phases": phases} if phases is not None else {}
            response = await asyncio.wait_for(client.get(f"/stream/project/{project_id}", params=params), timeout=5)
    finally:
        await cancellation_registry.end_project_admission(project_id)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    return _parse_sse_events(response.text)


# ============================================================================
# Session Content Streaming Tests
# ============================================================================

class TestContentStreaming:
    """Tests for session-based content streaming."""

    def test_stream_content_unknown_session_returns_404(self, base_test_client):
        """
        Given: Unknown session_id
        When: GET /stream-content/{session_id}
        Then: Returns 404
        """
        response = base_test_client.get("/stream-content/nonexistent-session-123")
        assert response.status_code == 404

    def test_retired_direct_generation_points_to_observer_without_dispatch(
        self, base_test_client, mock_ai_service, monkeypatch
    ):
        """The retired route returns 410 and observing saved content starts no model call."""
        session_id = "stream-retirement-session"
        monkeypatch.setitem(active_sessions, session_id, {
            "status": GenerationStatus.COMPLETED,
            "partial_content": "Saved generation.",
            "last_generated_content": "Saved generation.",
        })
        mock_ai_service.generate_content_stream = Mock(
            side_effect=AssertionError("Observation must not dispatch a provider")
        )
        mock_ai_service.generate_content.side_effect = AssertionError(
            "Observation must not dispatch a provider"
        )

        response = base_test_client.get(f"/stream-content-direct/{session_id}")
        assert response.status_code == 410
        assert f"GET /stream-content/{session_id}" in response.json()["detail"]
        assert base_test_client.get("/stream-content-direct/unknown-session").status_code == 410

        observed = base_test_client.get(f"/stream-content/{session_id}")
        assert observed.status_code == 200
        assert observed.headers["content-type"].startswith("text/event-stream")
        assert observed.text == 'data: {"type":"chunk","content":"Saved generation."}\n\n'
        mock_ai_service.generate_content_stream.assert_not_called()
        mock_ai_service.generate_content.assert_not_awaited()

    def test_stream_cancelled_session_streams_saved_draft_and_closes(
        self, base_test_client, monkeypatch
    ):
        """A cancelled session responds 200 SSE, emits its live draft, and terminates cleanly."""
        session_id = f"cancelled-stream-{uuid4().hex}"
        monkeypatch.setitem(active_sessions, session_id, {
            "status": GenerationStatus.CANCELLED,
            "partial_content": "Partial draft before cancellation.",
            "last_generated_content": "",
        })

        response = base_test_client.get(f"/stream-content/{session_id}")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.headers["cache-control"] == "no-cache"
        assert _parse_sse_events(response.text) == [
            {"type": "chunk", "content": "Partial draft before cancellation."}
        ]


# ============================================================================
# Phase-Specific Streaming Tests
# ============================================================================

class TestPhaseStreaming:
    """Tests for phase-specific streaming endpoints."""

    def test_stream_generation_unknown_session_returns_404(self, base_test_client):
        """
        Given: Unknown session_id
        When: GET /stream-generation/{session_id}
        Then: Returns 404
        """
        response = base_test_client.get("/stream-generation/nonexistent-session-123")
        assert response.status_code == 404

    def test_stream_qa_unknown_session_returns_404(self, base_test_client):
        """
        Given: Unknown session_id
        When: GET /stream-qa/{session_id}
        Then: Returns 404
        """
        response = base_test_client.get("/stream-qa/nonexistent-session-123")
        assert response.status_code == 404

    def test_stream_preflight_unknown_session_returns_404(self, base_test_client):
        """
        Given: Unknown session_id
        When: GET /stream-preflight/{session_id}
        Then: Returns 404
        """
        response = base_test_client.get("/stream-preflight/nonexistent-session-123")
        assert response.status_code == 404

    def test_stream_gransabio_unknown_session_returns_404(self, base_test_client):
        """
        Given: Unknown session_id
        When: GET /stream-gransabio/{session_id}
        Then: Returns 404
        """
        response = base_test_client.get("/stream-gransabio/nonexistent-session-123")
        assert response.status_code == 404

    def test_stream_generation_emits_phase_chunk(self, base_test_client, monkeypatch):
        """GET /stream-generation/{session_id} streams the session's generation content."""
        session_id = f"gen-stream-{uuid4().hex}"
        monkeypatch.setitem(active_sessions, session_id, {
            "status": GenerationStatus.COMPLETED,
            "current_phase": SessionPhase.GENERATING,
            "generation_content": "Live generation chunk.",
        })

        response = base_test_client.get(f"/stream-generation/{session_id}")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert _parse_sse_events(response.text) == [
            {"type": "chunk", "content": "Live generation chunk."}
        ]

    def test_stream_qa_emits_phase_chunk(self, base_test_client, monkeypatch):
        """GET /stream-qa/{session_id} streams the session's QA evaluation content."""
        session_id = f"qa-stream-{uuid4().hex}"
        monkeypatch.setitem(active_sessions, session_id, {
            "status": GenerationStatus.COMPLETED,
            "current_phase": SessionPhase.QA_EVALUATION,
            "qa_content": "Live QA evaluation chunk.",
        })

        response = base_test_client.get(f"/stream-qa/{session_id}")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert _parse_sse_events(response.text) == [
            {"type": "chunk", "content": "Live QA evaluation chunk."}
        ]


# ============================================================================
# Project Unified Streaming Tests
# ============================================================================

class TestProjectStreaming:
    """Tests for project-level unified streaming."""

    def test_stream_project_invalid_id_returns_400(self, base_test_client):
        """
        Given: Invalid project_id (too long)
        When: GET /stream/project/{project_id}
        Then: Returns 400
        """
        long_id = "a" * 200
        response = base_test_client.get(f"/stream/project/{long_id}")
        assert response.status_code == 400

    def test_stream_project_invalid_phases_returns_400(self, base_test_client):
        """
        Given: Invalid phase name
        When: GET /stream/project/{project_id}?phases=invalid
        Then: Returns 400
        """
        response = base_test_client.get(
            "/stream/project/test-project-123",
            params={"phases": "invalid_phase"}
        )
        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_stream_project_emits_connected_and_status_snapshot(self):
        """GET /stream/project/{project_id} connects with all phases and emits status snapshot."""
        project_id = f"stream-project-{uuid4().hex}"
        events = await _project_events(project_id)

        assert events[0]["type"] == "connected"
        assert events[0]["project_id"] == project_id
        assert set(events[0]["subscribed_phases"]) == VALID_PHASES
        assert events[1]["type"] == "status_snapshot"
        assert events[1]["phase"] == "status"
        assert events[1]["project"]["project_id"] == project_id

    @pytest.mark.asyncio
    async def test_stream_project_filters_requested_phases(self):
        """GET /stream/project/{project_id}?phases=generation,qa only delivers requested phases."""
        project_id = f"stream-phases-{uuid4().hex}"
        events = await _project_events(project_id, phases="generation,qa")

        assert events[0]["type"] == "connected"
        assert events[0]["subscribed_phases"] == ["generation", "qa"]
        assert events[1]["phase"] == "generation"
        assert events[1]["content"] == "generation sample"
        assert all(event.get("phase") != "preflight" for event in events)
        assert all(event.get("type") != "status_snapshot" for event in events)
